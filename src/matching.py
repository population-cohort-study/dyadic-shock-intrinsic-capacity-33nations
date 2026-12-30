"""Risk set construction, exact country-wave propensity matching and follow-up."""
import heapq
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

DESIGNS = {
    "A_never": ("strict_disabling_shock", False),
    "B_never": ("broad_disabling_or_cardiac_shock", False),
    "A_risk_set": ("strict_disabling_shock", True),
    "ADL_stroke_never": ("adl_stroke_shock", False),
}
LAG = ["age","sp_age","wealth_tertile","rural","ic4_z","psych_cont_z",
       "phys_cont_z","chronic_count","soc_active","vig_active"]
COV = ["age_tm1","age_sq_tm1","female","sp_age_tm1","educ_cat"] + [x+"_tm1" for x in LAG[2:]]
ENDPOINTS = ["cmm3_bin", "cmm4_bin", "cmpm_strict_bin", "cmpm_broad_bin", "dep_high_bin"]
ANCHOR = dict(exposed_shock=0, post_shock=0, female=0, educ_cat=1, wealth_tertile=1,
              rural=0, soc_active=0, vig_active=0, care_shared_buffer=0)


def risk_data(a, shock):
    """a is sorted by person and survey. No inference of health from missing diagnoses."""
    observed = a.partnered.eq(1)
    not_clear = observed & ~a[shock].eq(0)
    earlier = not_clear.groupby(a.person_uid).cumsum().gt(not_clear.astype(int))
    prior_ok = a.person_uid.eq(a.person_uid.shift()) & a.spouse_uid.eq(a.spouse_uid.shift())
    prior_ok &= a.spell.eq(a.spell.shift()) & a.survey_order.diff().eq(1)
    prior_ok &= a.eligible_baseline.shift().eq(1) & a.ic4_z.shift().notna() & a[shock].shift().eq(0)
    eligible = prior_ok & a.linked.eq(1) & ~earlier & a.ic4_z.notna() & a[shock].notna()
    # An unascertained shock cannot certify a never-shocked spouse.
    never = ~not_clear.groupby([a.person_uid, a.spell]).transform("any")
    current = ["person_uid","couple_id","spell","cohort","country_iso","wave","wave_year",
               "survey_order","female","educ_cat"]
    risk = a.loc[eligible, current].rename(columns={"wave":"index_wave","wave_year":"year_t0",
                                                    "survey_order":"order_t0"})
    risk["exposed_shock"] = a.loc[eligible,shock].astype(int)
    risk["never"] = never[eligible].astype(int)
    for k in LAG:
        risk[k+"_tm1"] = a[k].shift()[eligible]
    risk["age_sq_tm1"] = risk.age_tm1 ** 2
    risk["wave_tm1"] = a.wave.shift()[eligible].astype(int)
    risk["year_tm1"] = a.wave_year.shift()[eligible]
    return risk


def logit_ps(g, y, covariates=COV):
    """Unit ridge penalty on standardized terms. Unpenalized intercept.

    Nominal missing levels are separate dummies. For numeric variables with
    >20% missing, observed values enter as quantile bands plus an unknown level.
    """
    cols = []
    for k in covariates:
        v = g[k].to_numpy(float)
        miss = ~np.isfinite(v)
        obs = v[~miss]
        if not len(obs):
            continue
        if miss.any():
            cols.append(miss)
        if k in ("educ_cat","wealth_tertile_tm1"):
            cols.extend([v == 2, v == 3])
        elif k == "age_sq_tm1":
            cols.append((g.age_tm1.to_numpy()-g.age_tm1.mean())**2)
        elif np.isin(obs, [0,1]).all():
            cols.append(v == 1)
        elif miss.mean() > .2:
            cols.extend(v > q for q in np.unique(np.quantile(obs, [.25,.50,.75])))
        else:
            cols.append(np.where(miss, np.median(obs), v))
    x = np.column_stack(cols).astype(float)
    sd = x.std(axis=0)
    x = ((x - x.mean(axis=0))[:,sd>0] / sd[sd>0])
    x = np.column_stack((np.ones(len(g)), x))
    b = np.zeros(x.shape[1])
    b[0] = np.log(y.mean()/(1-y.mean()))

    def objective(b):
        z = x @ b
        gradient = x.T @ (expit(z)-y)
        gradient[1:] += b[1:]
        return np.logaddexp(0., z).sum() - y@z + .5*(b[1:]@b[1:]), gradient

    fit = minimize(objective, b, method="L-BFGS-B", jac=True,
                   options=dict(maxiter=300, ftol=1e-13, gtol=1e-8))
    if not fit.success and abs(fit.jac).max() > 1e-4:
        raise RuntimeError(f"PS failure {fit.message}")
    return x @ fit.x


def closest(logit, y, couples, caliper, *, order="descending"):
    """Highest logit case first by default, break exact ties in stable person order."""
    cases = np.flatnonzero(y == 1)
    controls = np.flatnonzero(y == 0)
    used = np.zeros(len(y), bool)

    def nearest(i):
        distance = np.abs(logit[controls] - logit[i])
        distance[used[controls] | (couples[controls] == couples[i])] = np.inf
        j = distance.argmin()
        return distance[j], i, controls[j]

    if order == "closest":
        # Distances can only increase as controls are consumed. Refresh stale
        # entries when they reach the front of the queue, before assignment.
        queue = [nearest(i) for i in cases]
        heapq.heapify(queue)
        while queue:
            d, i, j = heapq.heappop(queue)
            if d > caliper:
                break
            if used[j]:
                heapq.heappush(queue, nearest(i))
            else:
                used[j] = True
                yield i, j, d
        return
    if order not in ("ascending", "descending"):
        raise ValueError(f"Unknown case priority: {order}")
    priority = logit[cases] if order == "ascending" else -logit[cases]
    for case in cases[np.argsort(priority, kind="stable")]:
        d, i, j = nearest(case)
        if d <= caliper:
            used[j] = True
            yield i, j, d


def _stats(g, covariates=COV):
    x = g[list(covariates)].astype(float)
    for k in covariates:
        x[k+"_missing"] = x[k].isna().astype(float)
    for k in ("educ_cat","wealth_tertile_tm1"):
        for i in (1,2,3):
            x[k+"_"+str(i)] = x[k].eq(i).astype(float)
    left = x[g.exposed_shock.eq(1)]
    right = x[g.exposed_shock.eq(0)]
    diff = left.mean()-right.mean()
    sd = np.sqrt((left.var()+right.var())/2)
    return pd.DataFrame(dict(n_exposed=left.count(), n_controls=right.count(),
                             mean_exposed=left.mean(), mean_controls=right.mean(),
                             smd=(diff/sd).mask(diff.eq(0) & sd.eq(0),0.)))


def match(risk, design, covariates=COV, definition=None, *, order="descending"):
    _, riskset = DESIGNS[design] if definition is None else definition
    pool = risk if riskset else risk[risk.exposed_shock.eq(1) | risk.never.eq(1)]
    used = set()
    people, strata, before = [], [], []
    n = 0
    for (iso, w), available in pool.groupby(["country_iso","index_wave"], sort=True):
        # Chronological assignment within each country, including for not-yet exposed controls.
        g = available[~available.person_uid.isin(used)].copy().reset_index(drop=True)
        before.append(g)
        y = g.exposed_shock.to_numpy()
        treated, controls = int(y.sum()), int((y == 0).sum())
        row = dict(design=design,country_iso=iso,index_wave=w,cases=treated,
                   controls=controls,excluded_already_used=len(available)-len(g),pairs=0)
        strata.append(row)
        if not treated or not controls:
            continue
        z = logit_ps(g,y,covariates)
        cal = .2*z.std(ddof=1)
        g["logit_ps"] = z
        g["ps"] = ps = expit(z)
        g["caliper"] = cal
        cases_ps, controls_ps = ps[y==1], ps[y==0]
        row.update(case_min=cases_ps.min(),case_max=cases_ps.max(),control_min=controls_ps.min(),
                   control_max=controls_ps.max(),caliper=cal,
                   cases_outside_control_range=int(((cases_ps<controls_ps.min()) |
                                                     (cases_ps>controls_ps.max())).sum()))
        ix, ids, dist = [], [], []
        for i,j,delta in closest(z,y,g.couple_id.to_numpy(),cal,order=order):
            n += 1
            ix.extend([i,j])
            ids.extend([n,n])
            dist.extend([delta,delta])
        if ix:
            selected = g.iloc[ix].copy()
            selected["pair_id"] = ids
            selected["match_distance"] = dist
            used.update(selected.person_uid)
            row.update(pairs=len(ix)//2, max_distance=max(dist))
            people.append(selected)
    b = pd.concat(people, ignore_index=True)
    assert b.person_uid.is_unique and b.match_distance.le(b.caliper).all()
    pre, post = _stats(pd.concat(before,ignore_index=True),covariates), _stats(b,covariates)
    balance = pre.add_prefix("pre_").join(post.add_prefix("post_")).rename_axis("covariate").reset_index()
    balance["design"] = design
    balance["abs_smd_post"] = balance.post_smd.abs()
    balance["pass_010"] = balance.abs_smd_post.lt(.10)
    return b, balance, pd.DataFrame(strata)


def panel_for(a, b, design, definition=None):
    """Recover every observed visit with the index spouse in the same continuous spell."""
    shock, riskset = DESIGNS[design] if definition is None else definition
    keys = ["person_uid","couple_id","spell","cohort","country_iso","female","educ_cat"]
    x = a.drop(columns=["post_shock","exposed_shock"], errors="ignore").merge(
        b, on=keys, how="inner", validate="m:1").sort_values(["pair_id","person_uid","wave"])
    x["rel_wave"] = x.survey_order - x.order_t0
    x["rel_wave_number"] = x.wave - x.index_wave
    x["rel_time_yrs"] = (x.wave_year-x.year_t0).round(6)
    x["time_pre"] = x.rel_time_yrs.clip(upper=0)
    x["time_post"] = x.rel_time_yrs.clip(lower=0)
    x["post_shock"] = x.rel_time_yrs.ge(0).astype(int)
    if riskset:
        stop = x.exposed_shock.eq(0) & x.rel_wave.gt(0) & x[shock].eq(1)
        x = x[~stop.groupby(x.person_uid).cummax()].copy()
    assert x.loc[x.exposed_shock.eq(0),shock].eq(1).sum() == 0
    for k in (-1,0):
        current = x[x.rel_wave.eq(k)]
        assert current.person_uid.is_unique and len(current)==len(b)
        assert current.ic4_z.notna().all() and current.linked.eq(1).all()
        assert current[shock].eq(0 if k == -1 else current.exposed_shock).all()
    return x.reset_index(drop=True)
