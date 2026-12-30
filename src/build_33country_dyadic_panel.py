"""Build the analysis panels from the six supplied extracts. No network or installation."""
import os
import sys
sys.dont_write_bytecode = True
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import json
import re
import gc
import numpy as np
import pandas as pd

from harmonize import WAVES, COUNTRIES, CLEAN, RES, cohort_frame
from matching import ANCHOR, DESIGNS, ENDPOINTS, risk_data, match, panel_for

FILES = {"unmatched":"dyadic_unmatched_person_wave_33countries.csv",
         "primary":"dyadic_matched_piecewise_panel_33countries.csv",
         "ic5":"dyadic_matched_piecewise_panel_32countries_ic5.csv",
         "baseline":"dyadic_matched_baseline_t0_survival_33countries.csv"}


def save_panel(d, key):
    assert d.columns.is_unique and all(re.fullmatch("[A-Za-z0-9_]+", k) for k in d)
    anchor = d[list(ANCHOR)].eq(pd.Series(ANCHOR)).all(axis=1)
    if not anchor.any():
        raise ValueError(f"No genuine reference observation for {key}")
    # Select a real eligible control with the most observed values. Preserve all other rows.
    candidates = d.loc[anchor & d.eligible_baseline.eq(1) & d.ic4_z.notna()]
    if key == "unmatched":
        candidates = candidates[candidates.never_control_eligible.eq(1) &
                                candidates.broad_disabling_or_cardiac_shock.eq(0) &
                                candidates.ic5_z.notna()]
    if key == "ic5":
        candidates = candidates[candidates.ic5_z.notna()]
    if candidates.empty:
        candidates = d[anchor]
    chosen = candidates.isna().sum(axis=1).idxmin()
    assert d.index.is_unique
    order = np.arange(len(d))
    i = d.index.get_loc(chosen)
    order[1:i+1] = order[:i].copy()
    order[0] = i
    out = d.iloc[order]
    # Export categorical values, counts and IDs without floating point suffixes.
    for col in out.select_dtypes("float"):
        v = out[col].dropna().to_numpy()
        if np.equal(v, np.floor(v)).all() and not col.endswith("_z"):
            out[col] = out[col].astype("Int64")
    path = CLEAN / FILES[key]
    out.to_csv(path, index=False, chunksize=25000)
    head = pd.read_csv(path, nrows=1).iloc[0]
    assert all(head[k] == v for k,v in ANCHOR.items())
    print(key, len(out), "rows", int(anchor.sum()), "reference candidates", flush=True)
    return dict(filename=path.name, rows=len(out), people=int(out.person_uid.nunique()),
                countries_ic4=int(out.loc[out.ic4_z.notna(),"country_iso"].nunique()),
                countries_ic5=int(out.loc[out.ic5_z.notna(),"country_iso"].nunique()),
                anchor_candidates=int(anchor.sum()), anchor_uid=int(head.person_uid),
                anchor={k:int(head[k]) for k in ANCHOR})


def survival_baseline(x):
    # A genuine baseline record (post=0), with separately named concurrent variables.
    base = x[x.rel_wave.eq(-1)].set_index("person_uid").copy()
    t0 = x[x.rel_wave.eq(0)].set_index("person_uid")
    assert base.index.is_unique and t0.index.is_unique
    current = ["post_shock","age","sp_age","sp_adl_count","shock_adl","shock_stroke_vasc",
               "shock_dementia_cog","shock_load","multi_domain_shock","sp_heart","ic4_z","ic5_z",
               "soc_active","vig_active","care_shared_buffer","external_care_support",
               "sole_spousal_care","formal_prof_care","heavy_sole_spousal_caregiver"]
    base = base.join(t0[current + ENDPOINTS].add_suffix("_t0")).join(base[ENDPOINTS].add_suffix("_tm1"))
    base["joint_index"] = (base.soc_active_tm1 + base.vig_active_tm1 + base.external_care_support_t0).clip(upper=2)
    columns = {}
    for k in ENDPOINTS:
        prior = x.loc[x.rel_wave.lt(0) & x[k].eq(1),"person_uid"]
        for post in (False,True):
            tag = k + ("_gt0" if post else "_ge0")
            eligible = base[k].eq(0) & ~base.index.isin(prior)
            if post:
                eligible &= base[k+"_t0"].eq(0)
            rows = x[x.rel_wave.ge(int(post)) & x[k].notna() & x.person_uid.isin(base.index[eligible])]
            last = rows.groupby("person_uid").wave_year.max()
            hit = rows.loc[rows[k].eq(1)].groupby("person_uid").wave_year.min()
            columns[tag+"_event"] = last.index.to_series().isin(hit.index).astype(int)
            columns[tag+"_years"] = (hit.reindex(last.index).fillna(last)
                                     - base["year_t0" if post else "year_tm1"]).round(6)
    return base.join(pd.DataFrame(columns)).reset_index()


def main():
    for path in (CLEAN, RES):
        path.mkdir(exist_ok=True)
    audit = dict(cohorts={}, matching={}, files={})
    blocks = []
    for c in WAVES:
        info = audit["cohorts"][c] = {}
        blocks.append(cohort_frame(c,info))
        print(c, len(blocks[-1]), "interviews", flush=True)
    a = pd.concat(blocks,ignore_index=True)
    del blocks
    gc.collect()
    assert not a.duplicated(["person_uid","wave"]).any()
    country = []
    for code, (iso,name) in COUNTRIES.items():
        g = a[a.country_id.eq(code)]
        dyads = g[g.linked.eq(1)]
        country.append(dict(country_id=code,country_iso=iso,country_name=name,
                            interviews=len(g),linked_partner_visits=len(dyads),
                            unique_couples=dyads.couple_id.nunique(),
                            active_waves=",".join(map(str, sorted(g.wave.unique()))),
                            ic4_n=int(dyads.ic4_z.count()), ic5_n=int(dyads.ic5_z.count())))
    audit["active_dyads"] = country
    pd.DataFrame(country).to_csv(RES/"country_dyad_audit.csv",index=False)
    balances, strata, selected = [], [], []
    for label,(shock,riskset) in DESIGNS.items():
        risk = risk_data(a,shock)
        b, bal, st = match(risk,label)
        n = len(b)//2
        print(label,n,"pairs",b.country_iso.nunique(),"countries. max |SMD|",bal.abs_smd_post.max(),flush=True)
        print(bal.nlargest(3,"abs_smd_post")[["covariate","post_smd"]].to_string(index=False),flush=True)
        stats = audit["matching"][label] = dict(
            shock=shock, risk_set=riskset, pairs=n, persons=len(b),
            potential_incidents=int(risk.exposed_shock.sum()), available_incidents=int(st.cases.sum()),
            potential_control_visits=int((risk.exposed_shock.eq(0) & (risk.never.eq(1)|riskset)).sum()),
            countries=int(b.country_iso.nunique()), max_abs_smd=float(bal.abs_smd_post.max()),
            pass_010=bool(bal.pass_010.all()), distinct_people=int(b.person_uid.nunique()),
            distinct_couples=int(b.couple_id.nunique()), country_calendar_gaps=int((b.index_wave-b.wave_tm1>1).sum()),
            control_future_status_unrestricted=int(((b.never==0)&(b.exposed_shock==0)).sum()),
            kish_ess_people=len(b),kish_ess_per_arm=n,matched_pair_units=n)
        balances.append(bal)
        strata.append(st)
        selected.append(b.assign(design=label))
        if label=="A_never":
            primary = panel_for(a,b,label)
            # Unmatched flags refer to each person's actual qualifying incident, no pseudo-index.
            onset = risk[risk.exposed_shock.eq(1)].set_index("person_uid").index_wave
            assert onset.index.is_unique
            a["incident_wave"] = a.person_uid.map(onset)
            a["exposed_shock"] = a.incident_wave.notna().astype(int)
            a["post_shock"] = a.wave.ge(a.incident_wave).astype(int)
            a["at_risk_index"] = a.index.isin(risk.index).astype(int)
            a["never_control_eligible"] = a.index.isin(risk.index[risk.never.eq(1)]).astype(int)
        else:
            test = panel_for(a,b,label)
            stats["visits"] = len(test)
            del test
    pd.concat(balances).to_csv(RES/"table1_matched_balance_smd.csv",index=False)
    pd.concat(strata).to_csv(RES/"positivity_by_country_wave.csv",index=False)
    pd.concat(selected).to_csv(RES/"matched_index_assignments.csv",index=False)
    audit["matching"]["A_never"]["visits"] = len(primary)
    audit["files"]["primary"] = save_panel(primary,"primary")
    # Keep each matched participant's full history. Outcome-specific fits use observed values.
    audit["files"]["ic5"] = save_panel(primary[primary.cohort.ne("KLOSA")],"ic5")
    audit["files"]["baseline"] = save_panel(survival_baseline(primary),"baseline")
    audit["files"]["unmatched"] = save_panel(a,"unmatched")
    (RES/"harmonization_audit.json").write_text(
        json.dumps(audit,indent=2,allow_nan=False,default=lambda x:x.item()),encoding="utf-8")
    print("Build completed.",flush=True)


if __name__=="__main__":
    main()
