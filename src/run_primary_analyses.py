"""Reconstruct the matched analyses from the local exports and audit observed support."""
import os
import sys
sys.dont_write_bytecode = True
for name in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
import gc
import json
import re
import numpy as np
import pandas as pd
import scipy
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from build_33country_dyadic_panel import FILES
from harmonize import CLEAN, RES
from matching import ANCHOR, DESIGNS, ENDPOINTS, panel_for
import survival
import trajectory


def records(d):
    """Make missing estimates explicit JSON nulls."""
    return json.loads(d.to_json(orient="records",double_precision=15))


def verify_exports(audit):
    for name, filename in FILES.items():
        path = CLEAN / filename
        assert path.stat().st_size > 0
        head = pd.read_csv(path,nrows=1)
        assert all(re.fullmatch("[A-Za-z0-9_]+", key) for key in head)
        assert head.loc[0,list(ANCHOR)].to_dict() == ANCHOR
        assert audit["files"][name]["anchor_uid"] == head.person_uid.iloc[0]
    balance = pd.read_csv(RES/"table1_matched_balance_smd.csv")
    assert set(balance.design) == set(DESIGNS) and balance.post_smd.abs().lt(.1).all()
    d = pd.read_csv(CLEAN/FILES["primary"],low_memory=False)
    assert d.loc[d.ic4_z.notna(),"country_iso"].nunique() == 33
    assert d.loc[d.ic5_z.notna(),"country_iso"].nunique() == 32
    five = pd.read_csv(CLEAN/FILES["ic5"],usecols=["wave","person_uid","country_iso","ic5_z"])
    assert five.loc[five.ic5_z.notna(),"country_iso"].nunique() == 32
    assert not five.country_iso.eq("KOR").any()
    pd.testing.assert_frame_equal(five.sort_values(["person_uid","wave"],ignore_index=True),
        d.loc[d.cohort.ne("KLOSA"),five.columns].sort_values(["person_uid","wave"],ignore_index=True),
        check_dtype=False)
    base = pd.read_csv(CLEAN/FILES["baseline"])
    assert base.person_uid.is_unique and base.post_shock.eq(0).all() and base.post_shock_t0.eq(1).all()
    assert set(base.person_uid) == set(d.person_uid)
    assert len(base)*2 == d.rel_wave.isin([-1,0]).sum()
    return d,base


def verify_person_time(base, t3):
    for k in ENDPOINTS:
        for window,tag in [("t_ge_0","ge0"),("t_gt_0","gt0")]:
            rec = t3[(t3.design=="A_never") & (t3.outcome==k) &
                     (t3.window==window) & (t3.model=="Cox_Breslow")].iloc[0]
            for flag,group in enumerate(["control","exposed"]):
                a = base[base.exposed_shock==flag]
                t = a[f"{k}_{tag}_years"]
                y = a[f"{k}_{tag}_event"]
                assert t.notna().equals(y.notna()) and t.dropna().gt(0).all()
                assert t.count()==rec["n_"+group] and y.sum()==rec["events_"+group]
                assert np.isclose(t.sum(), rec["person_years_"+group])


def verify_design(d,design):
    shock, _ = DESIGNS[design]
    b = d[d.rel_wave.eq(0)]
    assert b.person_uid.is_unique and not d.duplicated(["person_uid","wave"]).any()
    g = b.groupby("pair_id")
    assert g.size().eq(2).all() and g.exposed_shock.sum().eq(1).all()
    assert g.country_iso.nunique().eq(1).all() and g.index_wave.nunique().eq(1).all()
    assert g.couple_id.nunique().eq(2).all() and d.groupby("person_uid").couple_id.nunique().eq(1).all()
    assert (g.logit_ps.max()-g.logit_ps.min()).le(g.caliper.first()+1e-12).all()
    assert d[d.rel_wave.eq(-1)].age.ge(50).all() and d.linked.eq(1).all()
    assert d.loc[d.rel_wave.lt(0),shock].eq(0).all()
    assert b[shock].eq(b.exposed_shock).all()
    assert not d.loc[d.exposed_shock.eq(0),shock].eq(1).any()
    assert np.allclose(d.wave_year-d.year_t0,d.rel_time_yrs)
    assert np.allclose(d.time_pre+d.time_post,d.rel_time_yrs)
    assert d.post_shock.eq(d.rel_time_yrs.ge(0)).all()
    assert d.loc[d.rel_wave.isin([-1,0]),"ic4_z"].notna().all()


def network(b):
    """Pairs linked through the same couple or through a partner changing spouses."""
    members = pd.concat([b[["pair_id",k]].rename(columns={k:"uid"})
                         for k in ("person_uid","spouse_uid")],ignore_index=True)
    ix = pd.Index(sorted(b.pair_id.unique()))
    x = ix.get_indexer(members.pair_id)
    y = ix.get_indexer(members.groupby("uid").pair_id.transform("min"))
    graph = coo_matrix((np.ones(len(x)), (x,y)),shape=(len(ix),len(ix)))
    _, labels = connected_components(graph,directed=False)
    return pd.Series(labels,index=ix)


def effective_sizes(d,design):
    b = d[d.rel_wave.eq(0)]
    component = network(b)
    rows = []
    for iso, block in [("All",d), *d.groupby("country_iso")]:
        for outcome in ["ic4_z","ic5_z"]:
            y = block[block[outcome].notna()]
            for e in (0,1):
                arm = y[y.exposed_shock==e]
                distinct = arm.drop_duplicates("person_uid")
                if not len(distinct):
                    continue
                sizes = distinct.pair_id.map(component).value_counts().to_numpy()
                rows.append(dict(design=design, country_iso=iso, outcome=outcome, exposed_shock=e,
                    observed_visits=len(arm), kish_ess_unit_weights=len(distinct),
                    dyads=distinct.couple_id.nunique(), connected_clusters=len(sizes),
                    cluster_size_ess=sizes.sum()**2/(sizes@sizes),
                    persons_tm1=int(arm.rel_wave.eq(-1).sum()), persons_t0=int(arm.rel_wave.eq(0).sum()),
                    persons_two_pre=arm[arm.rel_wave.lt(0)].groupby("person_uid").size().ge(2).sum(),
                    persons_followed=arm.loc[arm.rel_wave.gt(0),"person_uid"].nunique(),
                    persons_4yr=arm.loc[arm.rel_time_yrs.ge(4),"person_uid"].nunique(),
                    persons_6yr=arm.loc[arm.rel_time_yrs.ge(6),"person_uid"].nunique()))
    return rows, component


def connected_sensitivity(d,components):
    """OLS with the same coefficients and a broader cluster sandwich for reciprocal dyads."""
    obj = trajectory._Panel(d, "A_never")
    x = np.column_stack([obj.basis(),obj.cov,obj.fe])
    net = obj.p.pair_id.map(components).to_numpy()
    order = np.argsort(net,kind="stable")
    out = []
    for k in trajectory.OUTCOMES:
        values = obj.p[k].to_numpy(float)
        ix = order[np.isfinite(values[order])]
        fit = trajectory._fit(x[ix],values[ix],obj.person[ix],net[ix])["ols_pair_cluster"]
        for term in trajectory.PIECE:
            out.append(dict(design="A_never",outcome=k,term=term,model="ols_connected_cluster",
                            **obj.counts(np.isfinite(values)),
                            **trajectory._contrast(fit, trajectory._piece_vec(x.shape[1],term))))
    return out


def supplemental_checks(primary, audit, raw, selected):
    """Change one input at a time on the original matches. No changes to the exported scores."""
    extra = []
    # The disagreement concerns a component of the matching outcome too. This is a
    # fixed-match outcome sensitivity, not a new PS design or a corrected diagnosis.
    cf = primary.copy()
    change = (cf.cohort.eq("CHARLS") & cf.ic5_preset.notna() & cf.ic5_raw.notna()
              & cf.ic5_preset.ne(cf.ic5_raw))
    scale = audit["cohorts"]["CHARLS"]["z_reference"]["ic5_z"]["sd"]
    cf.loc[change,"ic5_z"] += (cf.loc[change,"ic5_preset"] - cf.loc[change,"ic5_raw"]) / scale
    cf.loc[change,"ic5_raw"] = cf.loc[change,"ic5_preset"]
    obj = trajectory._Panel(cf, "CHARLS_preset_on_comparable_visits")
    obj.base = obj.basis()
    for row in obj.piecewise(["ic5_z","ic5_raw"]):
        extra.append(dict(row, changed_visits=int(change.sum())))
    conflict = (cf.cohort.eq("MHAS") & cf.cmm3_bin.notna() & cf.cmm3_preset.notna()
                & cf.cmm3_bin.ne(cf.cmm3_preset))
    cf.loc[conflict,"cmm3_bin"] = cf.loc[conflict,"cmm3_preset"]
    s = survival.Study(cf)
    for strict in (False,True):
        f = s.followup("cmm3_bin",strict)
        info = dict(design="MHAS_preset_on_comparable_visits",outcome="cmm3_bin",
                    window="t_gt_0" if strict else "t_ge_0", changed_visits=int(conflict.sum()),
                    **s.rates(f))
        extra.extend(survival._run(s,f,info,"Cox_Breslow"))
    # Exclude index transitions across skipped national fieldwork rounds.
    consecutive = primary[primary.index_wave-primary.wave_tm1==1]
    obj = trajectory._Panel(consecutive, "numeric_adjacent_wave_only")
    obj.base = obj.basis()
    for row in obj.piecewise(["ic5_z","ic4_z"]):
        available = consecutive[row["outcome"]].notna()
        extra.append(dict(row, countries=consecutive.loc[available,"country_iso"].nunique()))
    # Audit how many risk-set controls actually have a subsequent shock and are censored.
    risk = selected[(selected.design=="A_risk_set") & selected.exposed_shock.eq(0)]
    keys = ["person_uid","couple_id","spell"]
    exposed_later = raw[raw.strict_disabling_shock.eq(1)].merge(
        risk[keys+["index_wave"]],on=keys,validate="m:1")
    assert exposed_later.wave.gt(exposed_later.index_wave).all()
    audit["matching"]["A_risk_set"]["controls_censored_at_future_shock"] = int(
        exposed_later.person_uid.nunique())
    return pd.DataFrame(extra)


def preset_summary(audit, key):
    metrics = {c:{w:v[key] for w,v in data["waves"].items()} for c,data in audit["cohorts"].items()}
    all_rows = [m for waves in metrics.values() for m in waves.values() if m["n_compared"]]
    independent = [m for m in all_rows if m["mode"]=="independent"]
    return dict(by_cohort_wave=metrics, n_compared=sum(m["n_compared"] for m in all_rows),
                n_independent=sum(m["n_compared"] for m in independent),
                n_disagree=sum(m["n_disagree"] for m in all_rows),
                max_abs_diff=max(m["max_abs_diff"] for m in all_rows),
                exact_all_comparable=all(m["exact"] for m in all_rows))


def main():
    audit = json.loads((RES/"harmonization_audit.json").read_text(encoding="utf-8"))
    primary,base = verify_exports(audit)
    checks = dict(trajectory=trajectory.check_numerics(), survival=survival.check_numerics())
    print("Verified CSV anchors, samples, balance and independent likelihood calculations.",flush=True)
    selected = pd.read_csv(RES/"matched_index_assignments.csv",low_memory=False)
    st = pd.read_csv(RES/"positivity_by_country_wave.csv")
    cols = ["person_uid","couple_id","spell","cohort","country_iso","country_name","region",
            "female","educ_cat","wave","survey_order","wave_year","linked","spouse_uid","age",
            "sp_adl_count","shock_adl","shock_stroke_vasc","shock_dementia_cog","multi_domain_shock",
            "soc_active","vig_active","external_care_support","sole_spousal_care","formal_prof_care",
            "heavy_sole_spousal_caregiver", *trajectory.OUTCOMES, *ENDPOINTS,
            *{k for k,_ in DESIGNS.values()}]
    ids = set(selected.person_uid)
    raw = pd.concat((chunk[chunk.person_uid.isin(ids)] for chunk in
                     pd.read_csv(CLEAN/FILES["unmatched"],usecols=cols,chunksize=75000)),ignore_index=True)
    t2, event, t3, t4, country, ess = [], [], [], [], [], []
    for design in DESIGNS:
        full = design == "A_never"
        matched = selected[selected.design.eq(design)].drop(columns="design")
        x = panel_for(raw,matched,design)
        verify_design(x,design)
        if full:
            keys = ["pair_id","person_uid","wave"]
            pd.testing.assert_frame_equal(primary[x.columns].sort_values(keys,ignore_index=True),
                    x.sort_values(keys,ignore_index=True),check_dtype=False)
            x = primary
        support, components = effective_sizes(x,design)
        ess.extend(support)
        strata = st[st.design.eq(design)]
        info = audit["matching"][design]
        info.update(connected_clusters=int(components.nunique()),
                    max_pairs_per_cluster=int(components.value_counts().max()),
                    strata=len(strata), strata_without_pairs=int(strata.pairs.eq(0).sum()),
                    cases_outside_control_range=int(strata.cases_outside_control_range.sum()),
                    matched_fraction=info["pairs"]/info["available_incidents"])
        print(design,len(x),"visits, fitting trajectories",flush=True)
        rows,ev,mods,states = trajectory.trajectories(x,design,full)
        t2.extend(rows)
        event.extend(ev)
        t4.extend(mods)
        country.extend(states)
        if full:
            t2.extend(connected_sensitivity(x,components))
        print(design,"fitting clinical endpoints",flush=True)
        rows,mods = survival.survival(x,design,full)
        t3.extend(rows)
        t4.extend(mods)
        del x
        gc.collect()
    t2,t3,t4,country,event,ess = map(pd.DataFrame,(t2,t3,t4,country,event,ess))
    verify_person_time(base,t3)
    assert len(t2)==len(DESIGNS)*120+60 and len(t3)==len(DESIGNS)*30
    assert t2.status.eq("ok").all() and t3.ratio.notna().all()
    assert len(event)==35 and country.loc[country.scope=="country","country_iso"].nunique()==33
    extra = supplemental_checks(primary, audit, raw, selected)
    tables = {"table2_piecewise_lmm_trajectories":t2, "table3_incident_multimorbidity_cox_logit":t3,
              "table4_resilience_buffers_and_subgroups":t4,"table_s1_33countries_sample_and_effects":country,
              "table_s2_relative_wave_event_study":event,"table_s3_effective_sample_size":ess,
              "table_s4_source_and_calendar_sensitivity":extra}
    for name,table in tables.items():
        assert not table.empty
        table.to_csv(RES/(name+".csv"),index=False)
    main_ic = t2[(t2.model=="ols_pair_cluster") & t2.outcome.isin(["ic4_z","ic5_z"])]
    main_clinical = t3[(t3.design=="A_never") & (t3.model=="Cox_Breslow")]
    summary = dict(
        primary="A_never", reason="Incident disability, stroke or cognitive diagnosis/proxy. Broad cardiac history can occur without a disabling transition.",
        software={"python":sys.version.split()[0],"pandas":pd.__version__,"numpy":np.__version__,"scipy":scipy.__version__},
        estimators="Local NumPy/SciPy Gaussian random-intercept ML, pair-cluster OLS, country-stratified Breslow Cox, logit and cloglog with pair-cluster sandwich.",
        checks=dict(country_count_ic4=33,country_count_ic5=32,all_row1_anchors=True,all_matched_abs_smd_below_010=True,
                    clinical_counts_and_person_years_reconciled=True,solver_max_abs_errors=checks,
                    all_ps_distances_within_caliper=True,all_designs_no_person_reuse=True),
        files=audit["files"], active_dyads=audit["active_dyads"], matching=audit["matching"],
        ic5_verification=preset_summary(audit,"ic5"), cmm3_verification=preset_summary(audit,"cmm3"),
        detailed_source_audit="harmonization_audit.json",
        mhas_sensory={w:v["mhas_sensory"] for w,v in audit["cohorts"]["MHAS"]["waves"].items()},
        table_rows={k:len(t) for k,t in tables.items()},
        estimation_status={k:t.status.value_counts().to_dict() for k,t in tables.items() if "status" in t},
        pooled_support=records(ess[ess.country_iso=="All"]),
        event_study_pretests=records(event.loc[event.rel_wave.eq(-1),
            ["outcome","pre_joint_chi2","pre_joint_df","pre_joint_p"]]),
        nominal_pre_leads_below_005=records(event.loc[event.rel_wave.lt(-1) & event.p_value.lt(.05),
            ["outcome","rel_wave","beta","ci_low","ci_high","p_value"]]),
        main_survival_fits_with_nuisance_penalty=int(t3.nuisance_l2.gt(0).sum()),
        trajectory_comparison=records(main_ic[["design","outcome","term","beta","se","ci_low","ci_high","z","p_value"]]),
        primary_cox=records(main_clinical[["outcome","window","ratio","ratio_low","ratio_high","p_value",
            "rate_control_per_1000_py","rate_exposed_per_1000_py","crude_excess_per_1000"]]),
        meta=records(country[(country.scope=="pooled") & (country.region=="All")]),
        cautions=[
            "Five-point CHARLS disagreements retained using the extracted five-item IADL count. HRS W14/15 orientation is preset-derived.",
            "MHAS heart attack is the available cardiac measure. Some diagnosis triplets have both CMM preset labels.",
            "A never-shocked comparison selects on future observations. The risk-set sensitivity cannot establish absence of bias.",
            "Check the event-study leads as well as the linear pre-trend. A nonsignificant slope test does not establish parallel trends.",
            "Joint index and formal, external and sole care analyses require observed inputs. Care at t0 may respond to disability severity.",
            "Country-specific slopes and long horizons require support. The paired change meta-analysis is a separate two-visit contrast.",
            "ESS is based on unit person weights. Pair, couple and connected-cluster counts describe dependence separately."])
    (RES/"primary_analysis_summary.json").write_text(
        json.dumps(summary,indent=2,allow_nan=False,default=lambda x:x.item()),encoding="utf-8")
    print(main_ic[main_ic.design=="A_never"][["outcome","term","beta","se","p_value"]].to_string(index=False))
    print("Primary analysis completed.",flush=True)


if __name__=="__main__":
    main()
