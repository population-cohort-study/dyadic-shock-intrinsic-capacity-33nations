"""Read-only reconstruction, spouse balance and two-partner sensitivity models.

All joins and matches occur in memory. Only aggregate summaries leave this module.
"""
import os
import sys
sys.dont_write_bytecode = True
for _name in ("OPENBLAS", "MKL", "OMP", "NUMEXPR"):
    os.environ[_name + "_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
import harmonize
import matching
import survival
import trajectory


DESIGN = "Dual_risk_strict"
DEFINITION = matching.DESIGNS["A_risk_set"]
SPOUSE = {k: "sp_" + k + "_tm1" for k in
          ("ic4_z", "psych_cont_z", "phys_cont_z", "chair_diff", "chronic_count", "dep_high_bin")}
COVARIATES = [*matching.COV, *SPOUSE.values()]
CLINICAL = ("cmpm_broad_bin", "cmpm_strict_bin", "cmm3_bin")


def _linked_risk(a):
    """Require the spouse's own same-wave interview with the same couple identifier."""
    assert not a.duplicated(["person_uid", "wave"]).any()
    risk = matching.risk_data(a, DEFINITION[0])
    # risk_data requires an immediately preceding interview with the same spouse.
    prior = a.iloc[risk.index.to_numpy() - 1]
    assert np.array_equal(prior.person_uid, risk.person_uid)
    assert np.array_equal(prior.wave, risk.wave_tm1)
    risk["spouse_at_baseline"] = prior.spouse_uid.to_numpy()
    risk["later_bmi"] = prior.bmi_source_wave.gt(prior.wave).to_numpy()
    risk["later_hearing"] = prior.hearing_source.eq(2).to_numpy()
    rename = dict(person_uid="spouse_at_baseline", wave="wave_tm1", **SPOUSE)
    spouse = a[["couple_id", *rename]].rename(columns=rename)
    spouse["later_spouse"] = a.bmi_source_wave.gt(a.wave) | a.hearing_source.eq(2)
    risk = risk.merge(spouse, how="left", on=["spouse_at_baseline", "couple_id", "wave_tm1"],
                      validate="m:1", indicator=True)
    # An absent reciprocal link leaves all six spouse scores unknown.
    risk["later_spouse"] = risk.later_spouse.eq(True)
    return risk


def _primary(risk):
    """Recover the actual pre-match risk set after earlier assignments in each country."""
    index = pd.read_csv(harmonize.RES / "matched_index_assignments.csv",
                        usecols=["person_uid", "index_wave", "pair_id", "design", "exposed_shock"])
    primary = index[index.design.eq("A_never")].set_index("person_uid")
    assert primary.index.is_unique and len(primary) == 22252
    # Verify the original country-wave fits and deterministic assignment order.
    rebuilt, _, _ = matching.match(risk, "A_never")
    assert np.array_equal(primary.index, rebuilt.person_uid)
    for k in ("index_wave", "pair_id", "exposed_shock"):
        assert np.array_equal(primary[k], rebuilt[k])
    assigned = risk.person_uid.map(primary.index_wave)
    available = (risk.exposed_shock.eq(1) | risk.never.eq(1)) & (
        assigned.isna() | assigned.ge(risk.index_wave))
    selected = risk.index_wave.eq(assigned)
    assert selected.sum() == len(primary) and available[selected].all()
    b = risk[selected]
    assert np.array_equal(b.exposed_shock, primary.loc[b.person_uid, "exposed_shock"])
    pre = matching._stats(risk[available], COVARIATES)
    post = matching._stats(b, COVARIATES)
    full = pre.add_prefix("pre_").join(post.add_prefix("post_"))
    archived = pd.read_csv(harmonize.RES / "table1_matched_balance_smd.csv")
    ref = archived.loc[archived.design.eq("A_never")].set_index("covariate")
    np.testing.assert_allclose(full.loc[ref.index, ref.columns.intersection(full.columns)],
                               ref[ref.columns.intersection(full.columns)], atol=1.e-12)
    table = full.loc[[v for k, v in SPOUSE.items() if k != "psych_cont_z"]].copy()
    for period in ("pre", "post"):
        table["abs_smd_" + period] = table[period + "_smd"].abs()
        table[period + "_n"] = table[period + "_n_exposed"] + table[period + "_n_controls"]
    table["design"] = "A_never"
    table["pass_010"] = table.abs_smd_post.lt(.10)
    assert (b.loc[b.later_bmi, "cohort"].eq("ELSA") & b.loc[b.later_bmi, "wave_tm1"].eq(5)).all()
    assert (b.loc[b.later_hearing, "cohort"].eq("MHAS") & b.loc[b.later_hearing, "wave_tm1"].eq(3)).all()
    affected = b.later_bmi | b.later_hearing
    forward = dict(elsa=int(b.later_bmi.sum()), mhas=int(b.later_hearing.sum()),
                   pairs=int(primary.loc[b.loc[affected, "person_uid"], "pair_id"].nunique()),
                   pre_opportunities=int(available.sum()), pre_linked=int(risk.loc[available,"_merge"].eq("both").sum()),
                   post_linked=int(b._merge.eq("both").sum()))
    return table.rename_axis("covariate").reset_index().to_dict("records"), forward


def _models(x, design):
    """Same local pair-clustered estimators as for the other designs, plus six covariates."""
    obj = trajectory._Panel(x, design)
    obj.base = obj.basis()
    # The standardization and median fill are based on one record per participant.
    first = ~obj.p.person_uid.duplicated()
    baseline = obj.p[first].set_index("person_uid")
    sp = survival._adjustment(baseline, SPOUSE.values())
    subject = baseline.index.get_indexer(obj.p.person_uid)
    obj.cov = np.column_stack([obj.cov, np.column_stack(list(sp.values()))[subject]])
    piece = obj.piecewise(trajectory.OUTCOMES)
    study = survival.Study(x)
    ordered = baseline.sort_index()
    assert np.array_equal(ordered.exposed_shock, study.e)
    assert np.array_equal(ordered.index, np.sort(x.person_uid.unique()))
    study.adjust.update(survival._adjustment(ordered, SPOUSE.values()))
    clinical = []
    for endpoint in CLINICAL:
        for lagged in (True, False):
            f = study.followup(endpoint, lagged)
            row = dict(design=design, outcome=endpoint, window="t_gt_0" if lagged else "t_ge_0",
                       **study.rates(f))
            clinical.extend(survival._run(study, f, row, model="Cox_Breslow"))
    assert len(clinical) == 6
    assert all(r["status"] in ("ok", "large_nuisance_coefficient") for r in piece + clinical)
    return piece, clinical


def _assign(strict, design, order):
    b, bal, strata = matching.match(strict, design, COVARIATES, DEFINITION, order=order)
    assert b.person_uid.is_unique and b.groupby("pair_id").couple_id.nunique().eq(2).all()
    assert not b[["later_bmi", "later_hearing", "later_spouse"]].any().any()
    largest = float(bal.abs_smd_post.max())
    ic4 = bal.loc[bal.covariate.eq(SPOUSE["ic4_z"]), "abs_smd_post"].item()
    summary = dict(order=order, pairs=len(b)//2, people=len(b), countries=b.country_iso.nunique(),
                   max_abs_smd=largest, spouse_ic4_abs_smd=ic4, max_below_003=largest < .03,
                   spouse_ic4_below_001=ic4 < .01, eligible=len(strict),
                   available=int(strata.cases.sum() + strata.controls.sum()))
    return b, bal, summary


def _analyse_order(a, strict, design, order):
    b, bal, summary = _assign(strict, design, order)
    x = matching.panel_for(a, b, design, DEFINITION)
    keys = ["person_uid", "couple_id", "spell"]
    controls = b.loc[b.exposed_shock.eq(0), [*keys, "order_t0"]]
    hits = a.loc[a[DEFINITION[0]].eq(1), [*keys, "survey_order"]].merge(controls, on=keys, validate="m:1")
    stop = hits[hits.survey_order.gt(hits.order_t0)].groupby("person_uid").survey_order.min()
    assert not x.survey_order.ge(x.person_uid.map(stop)).any()
    summary.update(visits=len(x), controls_censored_at_later_shock=len(stop), balance=bal.to_dict("records"))
    piece, clinical = _models(x, design)
    return summary, piece, clinical


def dual_analysis():
    a = pd.concat([harmonize.cohort_frame(c, {}) for c in harmonize.WAVES], ignore_index=True)
    risk = _linked_risk(a)
    spouse_balance, forward = _primary(risk)
    respondent_future = risk.later_bmi | risk.later_hearing
    strict = risk[~(respondent_future | risk.later_spouse)]
    # The original highest-logit-first rule narrowly missed the specified spouse
    # balance threshold. The closest-first rule was selected on balance alone.
    dual, piece, direct = _analyse_order(a, strict, DESIGN, "closest")
    dual.update(opportunities=len(risk), respondent_future=int(respondent_future.sum()),
                spouse_only_future=int((risk.later_spouse & ~respondent_future).sum()))
    prior = pd.read_csv(harmonize.RES / "table3_incident_multimorbidity_cox_logit.csv")
    prior = prior[prior.model.eq("Cox_Breslow") & prior.outcome.isin(CLINICAL)]
    clinical = prior.dropna(axis=1, how="all").to_dict("records") + direct
    assert len({(r["design"], r["outcome"], r["window"]) for r in clinical}) == len(clinical) == 30

    # Post-hoc diagnostic of greedy assignment order, separate from the five designs.
    # Ascending priority is a balance-only check. Retain all results using the
    # original case priority to make the post-hoc choice of order explicit.
    _, _, ascending = _assign(strict, "Ascending_check", "ascending")
    check, traj, cox = _analyse_order(a, strict, "Dual_risk_order_check", "descending")
    check.update(trajectory=traj, cox=cox, ascending_balance=ascending)
    return dict(spouse_balance=spouse_balance, forward_baseline=forward, dual=dual,
                dual_trajectory=piece, design_cox=clinical, dual_order_check=check)
