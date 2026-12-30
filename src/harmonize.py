"""Read local wide extracts, preserve missing values and resolve directed spouse links."""
from pathlib import Path
import json
import re

import numpy as np
import pandas as pd

from outcomes import outcomes, _at_least

ROOT = Path(__file__).resolve().parents[1]
RAW, CLEAN, RES = (ROOT / name for name in ("data_raw", "data_clean", "results"))
WAVES = {
    "HRS": (10, [2010., 2012., 2014., 2016., 2018., 2020.]),
    "ELSA": (5, [2010.5, 2012.5, 2014.5, 2016.5, 2018.5, 2021.5]),
    "SHARE": (4, [2011., 2013., 2015., 2017., 2019.8, 2021.8]),
    "CHARLS": (1, [2011.5, 2013.5, 2015.5, 2018.5]),
    "KLOSA": (3, [2010., 2012., 2014., 2016., 2018., 2020.]),
    "MHAS": (3, [2012.5, 2015.5, 2018.5, 2021.5]),
}
NON_SHARE = {"HRS": 1, "ELSA": 2, "CHARLS": 3, "KLOSA": 4, "MHAS": 5}
COUNTRIES = {
    1: ("USA","United States"), 2: ("ENG","England"), 3: ("CHN","China"),
    4: ("KOR","South Korea"), 5: ("MEX","Mexico"),
    11: ("AUT","Austria"), 12: ("DEU","Germany"), 13: ("SWE","Sweden"),
    14: ("NLD","Netherlands"), 15: ("ESP","Spain"), 16: ("ITA","Italy"),
    17: ("FRA","France"), 18: ("DNK","Denmark"), 19: ("GRC","Greece"),
    20: ("CHE","Switzerland"), 23: ("BEL","Belgium"), 25: ("ISR","Israel"),
    28: ("CZE","Czechia"), 29: ("POL","Poland"), 30: ("IRL","Ireland"),
    31: ("LUX","Luxembourg"), 32: ("HUN","Hungary"), 33: ("PRT","Portugal"),
    34: ("SVN","Slovenia"), 35: ("EST","Estonia"), 47: ("HRV","Croatia"),
    48: ("LTU","Lithuania"), 51: ("BGR","Bulgaria"), 53: ("CYP","Cyprus"),
    55: ("FIN","Finland"), 57: ("LVA","Latvia"), 59: ("MLT","Malta"),
    61: ("ROU","Romania"), 63: ("SVK","Slovakia"),
}
REGIONS = {iso: region for region, codes in {
    "North America": "USA MEX", "East Asia": "CHN KOR",
    "Northern Europe": "ENG IRL SWE DNK EST LTU FIN LVA",
    "Western Europe": "AUT DEU NLD FRA CHE BEL LUX",
    "Eastern Europe": "CZE POL HUN BGR ROU SVK",
    "Southern Europe": "ESP ITA GRC PRT SVN HRV MLT",
    "Western Asia": "ISR CYP",
}.items() for iso in codes.split()}
ZS = {"ic5_raw":"ic5_z", "ic4_raw":"ic4_z", "ic3_nonbmi_raw":"ic3_nonbmi_z",
      "cog_pts":"cog_z", "loc_pts":"loc_z", "phys_cont":"phys_cont_z",
      "psych_pts":"psych_z", "psych_cont":"psych_cont_z", "sens_pts":"sens_z",
      "vit_pts":"vit_z"}


def read_wide(c, info):
    folder = RAW / c
    labels = json.loads((folder / "column_dictionary.json").read_text(encoding="utf-8-sig"))
    d = pd.read_csv(folder / "extract.csv", low_memory=False,
                    dtype={"hrs_person_id": str, "merge_id": str})
    d.columns = d.columns.str.lower()
    info["source_people"] = len(d)
    assert d.iloc[:, 0].is_unique and d.iloc[:, 0].notna().all()
    info["negative_removed"] = {}
    info["high_removed"] = {}
    for key in d.select_dtypes("number"):
        x = d[key]
        if key.endswith("atotb"):
            if c == "ELSA":
                # No special codes in the column metadata, no negative spikes.
                info.setdefault("wealth_debt", {})[key] = {
                    "n_negative": int(x.lt(0).sum()), "minimum": float(x.min()),
                    "near_zero_counts": {str(i): int(x.eq(i).sum()) for i in range(-26, 0)},
                    "n_minus999999": int(x.eq(-999999).sum()),
                    "dictionary": next(a["label_en"] for a in labels if a["output_column"] == key)}
            continue
        bad = x.lt(0)
        if bad.any():
            info["negative_removed"][key] = int(bad.sum())
        if c == "CHARLS" and not re.fullmatch(r"(s\d+id|h\d+coupid)", key):
            high = x.ge(900)
            if high.any():
                info["high_removed"][key] = int(high.sum())
                bad |= high
        if bad.any():
            d[key] = x.mask(bad)
    return d


def link(d, c, w, pid, lookup, active, audit):
    """Use the partner's stable person identifier, never a wave-specific couple number."""
    s, h = f"s{w}", f"h{w}"
    audit["n_partner_interviews"] = int(active.sum())
    if c == "MHAS":
        # Resolve multiple couples in one household. Require unique, reciprocal matches.
        a = pd.DataFrame({"hh":d.unhhid, "id":pid, "age":d[f"r{w}agey"],
                          "other":d[s+"agey"]})[active].dropna()
        x = a.merge(a, on="hh", suffixes=("", "_s"))
        x = x[(x.id != x.id_s) & (x.age == x.other_s) & (x.other == x.age_s)]
        x = x[~x.id.duplicated(False) & ~x.id_s.duplicated(False)]
        spouse = pid.map(x.set_index("id").id_s)
        audit["multiple_couple_households"] = int(a.groupby("hh").size().gt(2).sum())
    else:
        suffix = {"HRS":"hhidpn","ELSA":"idauniq","CHARLS":"id",
                  "KLOSA":"pid","SHARE":"mergeid"}[c]
        raw = d[s + suffix]
        if c != "SHARE":
            raw = raw.where(raw.gt(0))
        spouse = raw.map(lookup)
        if h+"coupid" in d:
            hh = d[h+"coupid"].where(active & d[h+"coupid"].gt(0))
            g = pid.groupby(hh)
            alt = (g.transform("sum") - pid).where(g.transform("size") == 2)
            if c == "CHARLS":
                # Mixed length identifiers: validate the short form using the paired member.
                short = (d.merge_id.str[:-3] + d.merge_id.str[-2:]).astype("int64")
                ok = alt.map(pd.Series(short.values, index=pid)).eq(raw)
                audit["verified_short_ids"] = int(ok.sum())
                spouse = spouse.mask(ok, alt)
            conflict = active & alt.notna() & spouse.notna() & spouse.ne(alt)
            audit["couple_conflicts"] = int(conflict.sum())
            audit["couple_fallbacks"] = int((active & spouse.isna() & alt.notna()).sum())
            spouse = spouse.fillna(alt).mask(conflict)
    spouse = spouse.where(active & spouse.ne(pid))
    audit["unresolved"] = int((active & spouse.isna()).sum())
    return spouse


def binary(x):
    return x.where(x.isin((0, 1))).astype(float)


def positive(x):
    return x.gt(0).astype(float).where(x.notna())


def care(d, c, w, partnered):
    """Distinguish a recorded zero from an unobserved care module."""
    null = pd.Series(np.nan, index=d.index)
    r, s, h = f"r{w}", f"s{w}", f"h{w}"
    direct = formal = ext = sole = null
    if c in ("KLOSA", "ELSA"):
        direct = binary(d[r+("garcare" if c == "KLOSA" else "gscare1w")])
        heavy = direct
    else:
        if c == "SHARE":
            direct = binary(d.get(s+"rascare", null))
            child = binary(d.get(s+"rccare", null))
            forms = [binary(d.get(p+"rpcare", null)) for p in (s, h)]
            formal = pd.concat(forms, axis=1).max(axis=1)
            others = [child, formal]
        elif c == "CHARLS":
            direct, child, formal, relative = [binary(d[s+k]) for k in
                                               ("rscare","rccare","rfcare","rrcare")]
            others = [child, formal, relative]
        else:
            suf = "n" if c == "HRS" else ""
            direct, child, formal = [positive(d[s+k+suf]) for k in
                                      ("rascare","raccare","rafcare")]
            others = [child, formal]
        ext = _at_least(others, 1)
        sole = _at_least([direct, 1 - ext], 2)
        heavy = sole
    return pd.DataFrame(dict(direct_care=direct, sole_spousal_care=sole,
                             external_care_support=ext, formal_prof_care=formal,
                             care_shared_buffer=ext, heavy_sole_spousal_caregiver=heavy),
                        index=d.index).where(partnered, axis=0)


def wave_frame(d, c, w, year, pid, lookup, audit):
    r, s, h = f"r{w}", f"s{w}", f"h{w}"
    interviewed = d[r+"iwstat"].eq(1)
    active = interviewed & d[r+"mstat"].isin([1,3]) & d[s+"iwstat"].eq(1)
    spouse = link(d, c, w, pid, lookup, active, audit)
    country = d.country if c == "SHARE" else pd.Series(NON_SHARE[c], index=d.index)
    age = "agey_e" if c == "HRS" else "agey"
    sex = d.get("ragender", d.get("rasex"))
    wealth = d[("h"+h if c == "CHARLS" and w < 3 else r if c == "KLOSA" else h)+"atotb"]
    # Tied values receive the same tertile. Use the interviewed country-wave distribution.
    rank = wealth.where(interviewed).groupby(country).rank(pct=True, method="average")
    rural_key = (r if c == "KLOSA" else h)+"rural"
    rural = binary(d[rural_key]) if rural_key in d else pd.Series(0., index=d.index)
    count = d.get(h+("hhres" if c=="HRS" else "child"), pd.Series(np.nan, index=d.index))
    haschild = positive(count - (1 if c=="HRS" else 0))
    if c == "CHARLS":
        haschild = binary(d[h+"coresd"])
    social = binary(d[r+("socyr" if c in ("SHARE","ELSA") else "socwk")])
    if c == "CHARLS":
        vig = positive(d[r+"vgactx_c"])
    elif c in ("KLOSA","MHAS"):
        vig = binary(d[r+"vigact"])
    else:
        a = d[r+("vgactx_e" if c == "ELSA" else "vgactx")]
        vig = a.isin([1,2,3]).astype(float).where(a.between(1,5))
    drink = "drinkxw" if c == "SHARE" else "drinkev" if c in ("KLOSA","CHARLS") else "drink"
    dx_keys = {"HRS":["demene","alzhee"], "ELSA":["demene"], "SHARE":["alzdeme"],
               "CHARLS":["memrye"]}.get(c, [])
    dx = _at_least([binary(d[s+k]) for k in dx_keys], 1) if dx_keys else np.nan
    a = pd.DataFrame(dict(person_uid=pid, spouse_uid=spouse, cohort=c, cohort_id=list(WAVES).index(c)+1,
                          country_id=country, wave=w, wave_year=year, iwstat=d[r+"iwstat"],
                          sp_iwstat=d[s+"iwstat"], mstat=d[r+"mstat"], partnered=active.astype(int),
                          linked=spouse.notna().astype(int), age=d[r+age], sp_age=d[s+age],
                          female=sex.where(sex.isin([1,2]))-1, educ_cat=d.raeducl.where(d.raeducl.isin([1,2,3])),
                          net_wealth=wealth, wealth_tertile=np.ceil(3*rank), rural=rural,
                          rural_unavailable=int(rural_key not in d), hh_size_or_child=count,
                          has_children_or_multihh=haschild, smoke_now=binary(d[r+"smoken"]),
                          drink_alc=binary(d[r+drink]), soc_active=social, vig_active=vig,
                          sp_stroke=binary(d[s+"stroke"]),
                          sp_heart=binary(d[s+("hrtatte" if c=="MHAS" else "hearte")]),
                          sp_dementia_dx=dx))
    a["country_iso"] = country.map({k:v[0] for k,v in COUNTRIES.items()})
    a["country_name"] = country.map({k:v[1] for k,v in COUNTRIES.items()})
    a["region"] = a.country_iso.map(REGIONS)
    assert a.region.notna().all()
    a["couple_id"] = np.minimum(pid, spouse)*10000000 + np.maximum(pid, spouse)
    score = outcomes(d, c, w, audit)
    a = pd.concat([a, score, care(d, c, w, active)], axis=1)
    # Keep death records temporarily even if the respondent was not interviewed.
    return a.loc[interviewed | a.sp_iwstat.isin([5,6]) | a.iwstat.isin([5,6])].copy()


def cohort_frame(c, info):
    d = read_wide(c, info)
    key = d.iloc[:,0] if c == "SHARE" else d.iloc[:,0].astype("int64")
    pid = key.rank(method="dense").astype("int64") + (list(WAVES).index(c)+1)*1000000
    assert pid.is_unique
    lookup = pd.Series(pid.values, index=key)
    first, years = WAVES[c]
    info["waves"] = {}
    frames = []
    for w, year in enumerate(years, first):
        wave_audit = info["waves"][str(w)] = {}
        frames.append(wave_frame(d, c, w, year, pid, lookup, wave_audit))
    a = pd.concat(frames, ignore_index=True).sort_values(["person_uid","wave"], ignore_index=True)
    del frames, d
    # A known termination splits spells, including deaths recorded between interviews.
    end = a.mstat.isin([4,5,7,8]) | a.sp_iwstat.isin([5,6]) | a.iwstat.isin([5,6])
    a["spell"] = end.astype(int).groupby(a.person_uid).cumsum()
    a = a.loc[a.iwstat.eq(1)].reset_index(drop=True)
    a["survey_order"] = a.groupby("country_id").wave.rank(method="dense").astype(int)
    prev = a.spouse_uid.groupby(a.person_uid).ffill().shift()
    change = a.spouse_uid.notna() & prev.notna() & a.spouse_uid.ne(prev) & a.person_uid.eq(a.person_uid.shift())
    info["detected_spouse_changes"] = int(change.sum())
    a["spell"] += change.astype(int).groupby(a.person_uid).cumsum()
    a["eligible_baseline"] = (a.linked.eq(1) & a.age.ge(50)).astype(int)
    baseline = a[a.eligible_baseline.eq(1)].drop_duplicates("person_uid")
    info["baseline_people"] = len(baseline)
    info["z_reference"] = {}
    for src, dst in ZS.items():
        x = baseline[src].dropna()
        if not len(x):
            a[dst] = np.nan
            continue
        mu, sd = x.mean(), x.std()
        assert sd > 0
        info["z_reference"][dst] = dict(n=len(x), mean=float(mu), sd=float(sd))
        a[dst] = (a[src]-mu)/sd
    a["sp_adl"] = positive(a.sp_adl_count)
    a["sp_cog_z"] = np.nan
    a["sp_severe_cog"] = np.nan
    if c == "MHAS":
        x = baseline.sp_cog_pts.dropna()
        info["z_reference"]["sp_cog_z"] = dict(n=len(x),mean=float(x.mean()),sd=float(x.std()))
        z = a["sp_cog_z"] = (a.sp_cog_pts-x.mean())/x.std()
        prior = z.shift().where(a.person_uid.eq(a.person_uid.shift()) & a.spouse_uid.eq(a.spouse_uid.shift())
                                & a.survey_order.diff().eq(1) & a.spell.eq(a.spell.shift()))
        # Without a prior test, severe low scores are indeterminate, not incident declines.
        a["sp_severe_cog"] = (z.le(-2) & (prior-z).ge(1)).astype(float).where(
            z.notna() & (z.gt(-2) | prior.notna()))
    a["shock_adl"] = a.sp_adl
    a["shock_stroke_vasc"] = a.sp_stroke
    a["shock_dementia_cog"] = a.sp_severe_cog if c == "MHAS" else a.sp_dementia_dx
    components = [a.sp_adl, a.sp_stroke]
    a["adl_stroke_shock"] = _at_least(components, 1)
    if c != "KLOSA":
        components.append(a.shock_dementia_cog)
    a["strict_disabling_shock"] = _at_least(components, 1)
    a["broad_disabling_or_cardiac_shock"] = _at_least(components + [a.sp_heart], 1)
    a["shock_load"] = sum(components)
    a["multi_domain_shock"] = _at_least(components, 2)
    return a
