"""Wave outcomes for the six local extracts. Input is cleaned wide data, names lowercased.

Primary scores follow the specified item rules. The only domain reconstructed
from a preset is HRS W14/15 orientation, flagged so a check based on the same
total cannot be mistaken for an independent replication.
"""

import numpy as np
import pandas as pd


def _range(x, lo, hi):
    return x.where(x.between(lo, hi)).astype(float)


def _reverse(x):
    return 6.0 - _range(x, 1, 6).clip(upper=5)


def _at_least(items, k):
    """Three-valued threshold: resolve only if both bounds imply the same answer."""
    a = np.stack([x.to_numpy(dtype=float, na_value=np.nan) for x in items])
    lower = (a == 1).sum(axis=0)
    upper = lower + np.isnan(a).sum(axis=0)
    return pd.Series(np.where(lower >= k, 1., np.where(upper < k, 0., np.nan)),
                     index=items[0].index)


def _zero(x):
    return x.eq(0).astype(float).where(x.notna())


def _num(v):
    return float(v) if pd.notna(v) else None


def _describe(x):
    return dict(n=int(x.count()), mean=_num(x.mean()), sd=_num(x.std()),
                min=_num(x.min()), max=_num(x.max()))


def _counts(x):
    return {str(v): int(n) for v, n in x.value_counts().sort_index().items()}


def _audit_scores(score, preset, mode):
    valid = score.notna() & preset.notna()
    delta = score[valid] - preset[valid]
    r = None
    if valid.sum() >= 2 and score[valid].nunique() > 1 and preset[valid].nunique() > 1:
        r = _num(score[valid].corr(preset[valid]))
    return dict(mode=mode, n_score=int(score.count()), n_preset=int(preset.count()),
                n_compared=int(valid.sum()), n_disagree=int(delta.ne(0).sum()),
                corr=r, max_abs_diff=_num(delta.abs().max()),
                exact=bool(delta.eq(0).all()) if len(delta) else None,
                score_minus_preset=_counts(delta))


def _mhas_cognition(person):
    recall = _range(person("imrc8"), 0, 8) + _range(person("dlrc8"), 0, 8)
    orient = sum(_range(person(k), 0, 1) for k in ("mo", "dy", "yr"))
    return recall * (20 / 16) + orient * (4 / 3)


def outcomes(d, cohort, w, audit):
    """Return one row per source record, before selection of participants or dyads."""
    c = cohort
    nan = pd.Series(np.nan, index=d.index)

    def r(key):
        return d[f"r{w}{key}"]

    def s(key):
        return d[f"s{w}{key}"]

    # Function. Use known difficulties even when the exact total is indeterminate.
    adl_name = {"HRS": "adl5a", "CHARLS": "adlab_c", "KLOSA": "adlfiveb"}.get(c, "adla")
    max_adl = 6 if c == "CHARLS" else 5
    adl, sp_adl = (_range(p(adl_name), 0, max_adl) for p in (r, s))
    if c in ("ELSA", "KLOSA"):
        suffix = "a" if c == "ELSA" else "b"
        items = [_range(r(k + suffix), 0, 1) for k in ("phone", "meds", "money", "meals", "shop")]
        iadl = sum(items)
        any_iadl = _at_least(items, 1)
        if c == "KLOSA":
            summary = _range(r("iadlzb"), 0, 5)
            audit["iadl_summary"] = _audit_scores(iadl, summary, "five_items_vs_iadlzb")
            iadl = summary.fillna(iadl)
            any_iadl = (1 - _zero(summary)).fillna(any_iadl)
    else:
        key = {"HRS": "iadl5a", "SHARE": "iadlza", "CHARLS": f"iadl5_w{w}", "MHAS": "iadlfour"}[c]
        iadl = _range(r(key), 0, 4 if c == "MHAS" else 5)
        any_iadl = 1 - _zero(iadl)
    chair = 1 - _zero(adl) if c == "KLOSA" else _range(r("chaira"), 0, 1)
    loc = 5 * (1 - any_iadl) + (1 - chair)
    phys = -(adl + iadl + chair)

    # Vitality. Borrow exclusively from the designated measurement wave.
    bw = (6 if w <= 7 else 8) if c == "ELSA" else min(w, 3) if c == "CHARLS" else w
    bmi_key = f"r{bw}mbmi" if c in ("ELSA", "CHARLS") else f"r{bw}bmi"
    bmi = _range(d[bmi_key], 10, 80)
    mid, high = (23., 30.) if c in ("CHARLS", "KLOSA") else (25., 35.)
    vit = pd.Series(np.select([bmi < 18.5, bmi < mid, bmi < high, bmi.notna()],
                              [1., 3., 2., 0.], default=np.nan), index=d.index)
    audit["vitality"] = dict(bmi_source=bmi_key, valid=int(bmi.count()),
                             out_of_range=int((d[bmi_key].notna() & bmi.isna()).sum()))

    # Sensory. Codes for MHAS hearing source: 1 contemporaneous, 2 W4, 3 W3 vision.
    if c in ("KLOSA", "MHAS"):
        suffix = "a" if c == "KLOSA" else ""
        vision = _reverse(r("sight" + suffix))
        hearing = _reverse(r("hearing" + suffix))
    else:
        if c == "CHARLS":
            suffix = "" if w == 1 else f"_w{w}"
            dist, near, hearing = (_reverse(d["da0" + n + suffix]) for n in ("33", "34", "39"))
        else:
            dist, near, hearing = (_reverse(r(k)) for k in ("dsight", "nsight", "hearing"))
        vision = ((dist + near) * .5).fillna(dist).fillna(near)
        if c in ("ELSA", "HRS"):
            vision = vision.fillna(_reverse(r("sight")))
    hearing_source = pd.Series(1., index=d.index).where(hearing.notna())
    if c == "MHAS" and w == 3:
        next_hear = _reverse(d["r4hearing"])
        use_next = vision.notna() & hearing.isna() & next_hear.notna()
        use_vision = vision.notna() & hearing.isna() & next_hear.isna()
        hearing_source = hearing_source.mask(use_next, 2).mask(use_vision, 3)
        hearing = hearing.mask(use_next, next_hear).mask(use_vision, vision)
    sens = vision + hearing
    if c == "MHAS":
        audit["mhas_sensory"] = dict(sight_n=int(vision.count()), hearing_observed=int(r("hearing").count()),
                                     sources_on_scored_rows=_counts(hearing_source[sens.notna()]),
                                     **_describe(sens))

    # Mood and screening thresholds.
    if c in ("HRS", "ELSA"):
        dep, cut = _range(r("cesd"), 0, 8), 3
        psych = 8 - dep
    elif c == "SHARE":
        dep, cut = _range(r("eurod"), 0, 12), 4
        psych = 8 - (dep - 1).clip(0, 8)
    elif c == "CHARLS":
        dep, cut = _range(r("cesd10"), 0, 30), 10
        psych = 8 - np.ceil(dep * 8 / 30)
    elif c == "KLOSA":
        # Both versions have observed scores >10, up to 30 in this extract.
        raw = d.get(f"r{w}cesd10a", nan).fillna(d.get(f"r{w}cesd10b", nan))
        audit["klosa_cesd10"] = dict(**_describe(raw), counts=_counts(raw))
        dep, cut = _range(raw, 0, 30), 10
        psych = 8 - dep * 8 / 30
    else:
        dep, cut = _range(r("cesd_m"), 0, 9), 5
        psych = 8 - (dep * 8 / 9).round().clip(0, 8)
    elevated = dep.ge(cut).astype(float).where(dep.notna())
    audit["depression_threshold"] = cut

    ic3 = loc + sens + psych
    ic4 = loc + vit + sens + psych
    preset_key = f"ic_stroke_w{w}"
    preset = d.get(preset_key, nan)
    mode = "independent" if preset_key in d else "no_preset"
    sp_cog = nan
    inferred = pd.Series(0., index=d.index)
    if c == "KLOSA":
        cog = nan
        audit["cognition"] = "K-MMSE unavailable (PAR copyright removal)"
    elif c == "MHAS":
        cog, sp_cog = _mhas_cognition(r), _mhas_cognition(s)
    elif c == "HRS" and w >= 14:
        recall = _range(r("tr20p"), 0, 20).fillna(_range(r("tr20w"), 0, 20))
        orientation = preset - ic4 - recall
        valid = orientation.isin([0, 1, 2, 3, 4])
        cog = recall + orientation.where(valid)
        inferred = valid.astype(float)
        mode = "preset_derived_orientation_consistency_only"
        audit["hrs_orientation"] = dict(residual_counts=_counts(orientation),
                                        invalid=int((orientation.notna() & ~valid).sum()),
                                        missing_residual_with_preset=int((preset.notna() & orientation.isna()).sum()),
                                        subdomains={k: _describe(v[preset.notna()]) for k, v in
                                                    dict(cog=cog, loc=loc, vit=vit, sens=sens, psych=psych).items()})
    else:
        cog = _range(r("tr20"), 0, 20) + _range(r("orient"), 0, 4)
    ic5 = cog + ic4
    audit["ic5"] = _audit_scores(ic5, preset, mode)
    if c == "CHARLS":
        # Compare a residual to the explicit 5-item score. Never replace that score.
        implied = preset - (cog + vit + sens + psych + 1 - chair)
        valid = implied.notna() & iadl.notna()
        audit["charls_iadl_check"] = dict(
            implied_points=_counts(implied[valid]),
            implied_5_despite_difficulty=_counts(iadl[valid & implied.eq(5) & iadl.gt(0)]),
            implied_0_despite_no_difficulty=int((valid & implied.eq(0) & iadl.eq(0)).sum()))

    # CMM and CMPM, including negative answers provable despite a missing item.
    names = ["hibpe", "diabe", "hrtatte" if c == "MHAS" else "hearte", "stroke",
             "cancre", "respe" if c == "MHAS" else "lunge", "arthre"]
    disease = [_range(r(name), 0, 1) for name in names]
    chronic = sum(disease)  # A partial sum would silently classify missing conditions as absent.
    c3, c4 = disease[1:4], disease[:4]
    cmm3, cmm4 = _at_least(c3, 2), _at_least(c4, 2)
    cmpm3 = _at_least([_at_least(c3, 1), elevated], 2)
    cmpm4 = _at_least([_at_least(c4, 1), elevated], 2)
    key = f"cmm_w{w}"
    orig = d[key].map({"Yes": 1., "No": 0.}).astype(float) if key in d else nan
    audit["cmm3"] = _audit_scores(cmm3, orig, "independent" if key in d else "no_preset")
    audit["cmm3"]["source_counts"] = _counts(d[key]) if key in d else {}
    audit["cmm3"]["diagnoses"] = [f"r{w}{name}" for name in names[1:4]]
    if c == "MHAS" and key in d:
        # The local item covers heart attack. A mixed preset result for a fixed
        # diagnosis triplet cannot be resolved by changing the counting rule.
        joint = pd.DataFrame(dict(diabetes=c3[0], heart_attack=c3[1],
                                  stroke=c3[2], preset=orig)).dropna()
        observed = joint.groupby(["diabetes", "heart_attack", "stroke"])["preset"]
        audit["cmm3"]["triplets_with_both_preset_answers"] = int(observed.nunique().eq(2).sum())
    audit["scores"] = {key: _describe(val) for key, val in
                       dict(ic3_nonbmi_raw=ic3, ic4_raw=ic4, ic5_raw=ic5).items()}
    out = dict(adl_count=adl, sp_adl_count=sp_adl, iadl_count=iadl, chair_diff=chair,
               bmi=bmi, bmi_source_wave=pd.Series(float(bw), index=d.index).where(bmi.notna()),
               hearing_source=hearing_source, depression_score=dep,
               cog_pts=cog, sp_cog_pts=sp_cog, cog_from_preset=inferred.where(cog.notna()),
               loc_pts=loc, phys_cont=phys, vit_pts=vit, sens_pts=sens,
               psych_pts=psych, psych_cont=-dep, dep_high_bin=elevated,
               ic3_nonbmi_raw=ic3, ic4_raw=ic4, ic5_raw=ic5, ic5_preset=preset,
               cmm3_bin=cmm3, cmm3_preset=orig, cmm4_bin=cmm4,
               cmpm_strict_bin=cmpm3, cmpm_broad_bin=cmpm4, chronic_count=chronic)
    out.update(zip(("hypertension", "diabetes", "heart", "stroke", "cancer", "lung", "arthritis"), disease))
    return pd.DataFrame(out, index=d.index)
