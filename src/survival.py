"""Incident endpoint models, requiring only NumPy, pandas and SciPy.

The event time is the first positive interview. Follow-up starts at the last
required negative interview (t-1, or t0 for a strict post-index analysis).
Unobserved intermediate outcomes lengthen the next interval. A last negative
interview censors the subject. Thus no interval of length zero is assigned to
the concurrent events. All variance estimates cluster on matched pair.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import norm


ENDPOINTS = ("cmm3_bin", "cmm4_bin", "cmpm_strict_bin", "cmpm_broad_bin", "dep_high_bin")
CASE_FLAGS = ("shock_adl", "shock_stroke_vasc", "shock_dementia_cog")
CARE = ("external_vs_sole", "external_care_support", "formal_prof_care",
        "heavy_sole_spousal_caregiver", "joint_index")


def _adjustment(base, names):
    """Encode unknown binary/ordinal levels explicitly and flag numeric missingness."""
    cols = {}
    for name in names:
        a = base[name].to_numpy(float)
        missing = ~np.isfinite(a)
        if missing.all():
            continue
        if missing.any():
            cols[name + "_missing"] = missing.astype(float)
        if name in ("wealth_tertile_tm1", "educ_cat"):
            for k in (2, 3):
                cols[name + str(k)] = (a == k).astype(float)
        elif np.isin(a[~missing], [0, 1]).all():
            cols[name] = np.where(missing, 0., a)
        else:
            a = np.where(missing, np.nanmedian(a), a)
            cols[name] = (a - a.mean()) / max(a.std(), 1e-8)
            if name == "age_tm1":
                cols["age_sq_tm1"] = cols[name] ** 2
    return cols


@dataclass
class Followup:
    person: np.ndarray
    time: np.ndarray
    interval: np.ndarray
    wave: np.ndarray
    event: np.ndarray

    def take(self, keep):
        return Followup(*(a[keep] for a in vars(self).values()))

    def last(self):
        return self.take(np.flatnonzero(np.r_[self.person[1:] != self.person[:-1], True])
                         if len(self.person) else np.array([], dtype=int))


class Study:
    def __init__(self, panel):
        p = panel.sort_values(["person_uid", "rel_wave"])
        b = p.loc[p.rel_wave == 0].set_index("person_uid")
        prev = p.loc[p.rel_wave == -1].set_index("person_uid")
        if not b.index.is_unique or not prev.index.is_unique:
            raise ValueError("Duplicate person records at t0 or t-1")
        prev = prev.loc[b.index]
        self.n = len(b)
        self.row = b.index.get_indexer(p.person_uid)
        assert (self.row >= 0).all()
        self.wave = p.rel_wave.to_numpy(int)
        self.year = p.rel_time_yrs.to_numpy(float)
        self.origin = prev.rel_time_yrs.to_numpy(float)
        self.endpoint = {k: p[k].to_numpy(float) for k in ENDPOINTS}
        self.negative = {k: prev[k].eq(0).to_numpy() for k in ENDPOINTS}
        self.t0negative = {k: b[k].eq(0).to_numpy() for k in ENDPOINTS}
        self.country = pd.factorize(b.country_iso)[0]
        self.pair = pd.factorize(b.pair_id)[0]
        self.e = b.exposed_shock.to_numpy(float)
        assert (self.country >= 0).all() and (self.pair >= 0).all()
        self.adjust = _adjustment(b, ("age_tm1", "female", "sp_age_tm1", "educ_cat",
            "wealth_tertile_tm1", "rural_tm1", "ic4_z_tm1", "psych_cont_z_tm1",
            "phys_cont_z_tm1", "chronic_count_tm1", "soc_active_tm1", "vig_active_tm1"))
        self.severity = _adjustment(b, ("sp_adl_count", *CASE_FLAGS))
        self.mods = {k: b[k].to_numpy(float) for k in
            ("external_care_support", "formal_prof_care", "heavy_sole_spousal_caregiver",
             "soc_active_tm1", "vig_active_tm1", "female", "wealth_tertile_tm1")}
        for k in ("soc_active", "vig_active"):
            self.mods[k + "_t0"] = b[k].to_numpy(float)
        ext = self.mods["external_care_support"]
        self.mods["external_vs_sole"] = np.select(
            [ext == 1, b.sole_spousal_care.eq(1).to_numpy()], [1., 0.], default=np.nan)
        self.mods["joint_index"] = np.minimum(
            2, self.mods["soc_active_tm1"] + self.mods["vig_active_tm1"] + ext)
        self.mods["age_group"] = (b.age_tm1 >= 65).to_numpy(float)
        self.mods["wealth_tertile_tm1"] = self.mods["wealth_tertile_tm1"] - 1
        region, self.regions = pd.factorize(b.region, sort=True)
        self.mods["region"] = np.where(region < 0, np.nan, region)
        self.labels = dict(region=tuple(self.regions), external_vs_sole=("sole", "external"),
                           age_group=("50-64", "65+"), joint_index=("0", "1", "2-3"),
                           wealth_tertile_tm1=("1", "2", "3"))
        cases = b.loc[b.exposed_shock == 1]
        self.subtypes = {k: b.pair_id.isin(cases.loc[cases[k] == 1, "pair_id"]).to_numpy()
                         for k in CASE_FLAGS}
        if "multi_domain_shock" in cases:
            dose = cases.multi_domain_shock
        else:
            dose = cases[list(CASE_FLAGS)].sum(axis=1, min_count=1) - 1
        for label, select in [("single", dose == 0), ("multiple", dose >= 1)]:
            self.subtypes[label] = b.pair_id.isin(cases.loc[select, "pair_id"]).to_numpy()

    def followup(self, endpoint, strict):
        y = self.endpoint[endpoint]
        eligible = self.negative[endpoint].copy()
        eligible[self.row[(self.wave < 0) & (y == 1)]] = False
        if strict:
            eligible &= self.t0negative[endpoint]
        ok = eligible[self.row] & (self.wave >= int(strict)) & np.isin(y, [0, 1])
        first = np.full(self.n, 100, int)
        hit = ok & (y == 1)
        np.minimum.at(first, self.row[hit], self.wave[hit])
        ok &= self.wave <= first[self.row]
        i = self.row[ok]
        times = self.year[ok] - (0 if strict else self.origin[i])
        dt = np.diff(times, prepend=0.)
        if len(i):
            start = np.r_[True, i[1:] != i[:-1]]
            dt[start] = times[start]
        assert (dt > 0).all(), "Follow-up must be strictly increasing"
        return Followup(i, times, dt, self.wave[ok], y[ok])

    def rates(self, risk):
        out = {}
        last = risk.last()
        for group, label in [(0, "control"), (1, "exposed")]:
            mask = self.e[last.person] == group
            n = int(mask.sum())
            events = int(last.event[mask].sum())
            py = float(last.time[mask].sum())
            out.update({f"n_{label}": n, f"events_{label}": events,
                        f"person_years_{label}": py,
                        f"rate_{label}_per_1000_py": 1000 * events / py if py else np.nan,
                        f"crude_{label}_per_1000": 1000 * events / n if n else np.nan})
        out["crude_excess_per_1000"] = out["crude_exposed_per_1000"] - out["crude_control_per_1000"]
        return out


class Unsupported(Exception):
    """A target contrast is not identifiable from the observed risk sets."""


def _columns(h, n_target):
    """Prioritize the estimand, dropping only redundant nuisance columns."""
    keep = []
    residual = h.copy()
    for i in range(len(h)):
        if residual[i, i] > 1e-10 * max(1., h[i, i]):
            keep.append(i)
            residual -= np.outer(residual[:, i], residual[i]) / residual[i, i]
        elif i < n_target:
            raise Unsupported("collinear_target")
    return np.asarray(keep)


def _cum(x, starts, reverse=False):
    """Cumulative sum over distinct failure/censoring times within country."""
    if reverse:
        ends = np.r_[starts[1:], len(x)]
        return _cum(x[::-1], len(x) - ends[::-1])[::-1]
    total = x.cumsum(axis=0)
    offsets = total[starts] - x[starts]
    return total - np.repeat(offsets, np.diff(np.r_[starts, len(x)]), axis=0)


class Cox:
    """Stratified Cox partial likelihood with Breslow ties and score residuals."""
    def __init__(self, f, country):
        self.y = f.event
        t = f.time.round(8)
        self.starts = np.r_[0, np.where((country[1:] != country[:-1]) | (t[1:] != t[:-1]))[0]+1]
        self.strata = np.flatnonzero(np.isin(self.starts, np.r_[0, np.where(np.diff(country))[0]+1]))
        self.d = np.add.reduceat(f.event, self.starts)
        self.group = np.repeat(np.arange(len(self.d)), np.diff(np.r_[self.starts, len(t)]))
        self.intercepts = np.empty(0)

    def state(self, x, b, a, kind="step"):
        eta = x @ b
        w = np.exp(eta.clip(-45, 45))
        s0 = _cum(np.add.reduceat(w, self.starts), self.strata)
        if np.any(s0 <= 0):
            raise Unsupported("unstable_risk_set")
        ll = self.y @ eta - self.d @ np.log(s0)
        if kind == "likelihood":
            return ll
        wx = w[:, None] * x
        mu = _cum(np.add.reduceat(wx, self.starts, axis=0), self.strata) / s0[:, None]
        inc = self.d / s0
        expected = w * _cum(inc, self.strata, True)[self.group]
        info = x.T @ (x * expected[:, None]) - mu.T @ (mu * self.d[:, None])
        if kind == "sandwich":
            weighted_mu = _cum(inc[:, None] * mu, self.strata, True)
            score = x * (self.y - expected)[:, None] - self.y[:, None] * mu[self.group]
            score += w[:, None] * weighted_mu[self.group]
            return info, score
        return ll, x.T @ self.y - mu.T @ self.d, info, (lambda step: a)


class Discrete:
    """Country fixed effects profiled by block elimination of the Newton system."""
    def __init__(self, f, country, model):
        self.y = f.event
        self.starts = np.r_[0, np.where(np.diff(country))[0]+1]
        self.group = np.repeat(np.arange(len(self.starts)), np.diff(np.r_[self.starts, len(country)]))
        self.logit = model == "logit"
        self.offset = 0. if self.logit else np.log(f.interval)
        rate = np.add.reduceat(self.y, self.starts) / np.diff(np.r_[self.starts, len(self.y)])
        self.intercepts = (np.log(rate / (1-rate)) if self.logit
                           else np.log(-np.log1p(-rate)) - np.log(np.median(f.interval)))

    def state(self, x, b, a, kind="step"):
        eta = x @ b + a[self.group] + self.offset
        if self.logit:
            ll = -np.logaddexp(0, eta * (1-2*self.y)).sum()
            if kind == "likelihood":
                return ll
            p = expit(eta)
            u, w = self.y - p, p * (1-p)
        else:
            q = np.exp(eta.clip(-45, 45))
            ll = np.where(self.y, np.log(-np.expm1(-q)), -q).sum()
            if kind == "likelihood":
                return ll
            r = q / np.expm1(q.clip(max=500))
            u = np.where(self.y, r, -q)
            w = np.where(self.y, r * (q+r-1), q)
        total = np.add.reduceat(w, self.starts)
        if np.any(total < 1e-12):
            raise Unsupported("separated_country")
        wx = w[:, None] * x
        sx = np.add.reduceat(wx, self.starts, axis=0)
        mean = sx / total[:, None]
        info = x.T @ wx - mean.T @ sx
        if kind == "sandwich":
            return info, u[:, None] * (x - mean[self.group])
        su = np.add.reduceat(u, self.starts)
        return ll, x.T @ u - mean.T @ su, info, (lambda step: su / total - mean @ step)


def _fit(model, x, clusters, n_target, ridge=0.):
    """Newton fit and CR1 matched-pair covariance for the target coefficients."""
    a = model.intercepts
    keep = _columns(model.state(x, np.zeros(x.shape[1]), a)[2], n_target)
    x = np.ascontiguousarray(x[:, keep])
    b = np.zeros(len(keep))
    penalty = np.full(len(keep), ridge)
    penalty[:n_target] = 0.
    for iteration in range(40):
        ll, score, info, intercept_step = model.state(x, b, a)
        ll -= .5 * (penalty * b) @ b
        score -= penalty * b
        info += np.diag(penalty)
        db = np.linalg.solve(info, score)
        da = intercept_step(db)
        if max(np.max(np.abs(score)), np.max(abs(da), initial=0.)) < 1e-7:
            break
        step = 1.
        while step >= 1/4096:
            b1, a1 = b + step*db, a + step*da
            if model.state(x, b1, a1, "likelihood") - .5 * (penalty * b1) @ b1 >= ll - 1e-8:
                b, a = b1, a1
                break
            step *= .5
        else:
            raise Unsupported("failed_line_search")
    else:
        raise Unsupported("nonconvergence")
    info, scores = model.state(x, b, a, "sandwich")
    info += np.diag(penalty)
    if np.max(abs(b[:n_target])) > 15:
        raise Unsupported("separated_target")
    effect = scores @ np.linalg.inv(info)[:, :n_target]
    groups, membership = np.unique(clusters, return_inverse=True)
    if len(groups) < 2 or len(x) <= len(keep) + len(a):
        raise Unsupported("insufficient_clusters")
    summed = np.column_stack([np.bincount(membership, weights=v) for v in effect.T])
    scale = len(groups)/(len(groups)-1) * (len(x)-1)/(len(x)-len(keep)-len(a))
    cov = scale * (summed.T @ summed)
    status = "ok" if np.max(abs(b)) < 15 else "large_nuisance_coefficient"
    eta = x @ b
    if len(a):
        eta += a[model.group] + model.offset
    return b[:n_target], cov, eta, status, iteration+1


def _stable_fit(engine, x, pair, n_target):
    """Keep finite nuisance estimates under separation by sparse indicators.

    Neither country intercepts nor target effects are penalized. The tiny L2
    term enters the bread of the cluster sandwich, not its empirical scores.
    """
    nuisance = x[:, n_target:]
    cases = nuisance[engine.y == 1]
    # An all-zero or all-one event column may predict absence of events in
    # the complementary subgroup. Ignore globally constant columns.
    sparse = (((cases.max(axis=0) == 0) & (nuisance.max(axis=0) == 1)) |
              ((cases.min(axis=0) == 1) & (nuisance.min(axis=0) == 0)))
    if not sparse.any():
        try:
            result = _fit(engine, x, pair, n_target)
            if result[3] == "ok":
                return (*result, 0.)
        except (Unsupported, np.linalg.LinAlgError):
            pass
    ridge = 1e-5
    return (*_fit(engine, x, pair, n_target, ridge), ridge)


def _contrast(row, b, cov, vector):
    beta = float(vector @ b)
    se = float(np.sqrt(max(0., vector @ cov @ vector)))
    if not np.isfinite(se) or se < 1e-12:
        return dict(row, status="undefined_variance")
    z = beta/se
    lo, hi = beta-1.959963984540054*se, beta+1.959963984540054*se
    ratio, rlo, rhi = np.exp(np.clip([beta, lo, hi], -700, 700))
    return dict(row, beta=beta, se=se, ci_low=lo, ci_high=hi, z=z,
                p_value=float(2*norm.sf(abs(z))), ratio=ratio, ratio_low=rlo, ratio_high=rhi,
                **{row["measure"]: ratio})


def _run(s, risk, row, model="logit", modifier=None, within=False):
    """One fitted model, with level effects and interaction contrasts where applicable."""
    cox = model == "Cox_Breslow"
    labels = s.labels.get(modifier, ("0", "1")) if modifier else ("all",)
    row = dict(row, model=model, measure="OR" if model == "logit" else "HR",
               term="within_shocked" if within else "exposed_shock", severity_adjusted=int(within))
    f = risk.last() if cox else risk
    if modifier:
        row.update(modifier=modifier, reference=labels[0])
        keep = np.isfinite(s.mods[modifier][f.person])
        if within:
            keep &= s.e[f.person] == 1
        f = f.take(keep)
    # Strata with no events have no partial likelihood contribution. Binary
    # country intercepts with constant response have no finite MLE either.
    country = s.country[f.person]
    counts = np.bincount(country)
    events = np.bincount(country, weights=f.event)
    support = (events > 0) if cox else ((events > 0) & (events < counts))
    row["n_excluded_no_country_variation"] = int((~support[country]).sum())
    f = f.take(support[country])
    country = s.country[f.person]
    order = np.lexsort((-f.time.round(8), country)) if cox else np.argsort(country, kind="stable")
    f = f.take(order)
    i = f.person
    country = country[order]
    e = s.e[i]
    pair = s.pair[i]
    row.update(n_obs=len(i), n_people=len(np.unique(i)), n_pairs=len(np.unique(pair)),
               n_countries=int(support.sum()), n_events=int(f.event.sum()))
    if not len(i):
        return [dict(row, status="no_informative_followup")]
    level = s.mods[modifier][i] if modifier else np.zeros(len(i))
    cells = np.bincount((2*level+e).astype(int), weights=f.event, minlength=2*len(labels))
    den = np.bincount((2*level+e).astype(int), minlength=2*len(labels))
    if within:
        cells, den = cells[1::2], den[1::2]
    row["min_events_cell"] = int(cells.min())
    row["min_obs_cell"] = int(den.min())
    if np.any(cells == 0) or (not cox and np.any(cells == den)):
        return [dict(row, status="empty_or_separated_cell")]
    # Leading columns are the desired effects, followed by nuisance effects.
    m = [(level == k).astype(float) for k in range(1, len(labels))]
    target = m if within else [e] + [v*e for v in m]
    nuisance = [] if within else m
    for name, col in s.adjust.items():
        if modifier == "joint_index" and name.startswith(("soc_active", "vig_active")):
            continue  # do not condition on index components
        nuisance.append(col[i])
    if within:
        nuisance.extend(col[i] for col in s.severity.values())
    if not cox:
        nuisance.extend((f.wave == k).astype(float) for k in np.unique(f.wave)[1:])
        if model == "logit":
            nuisance.append(np.log(f.interval))
    x = np.column_stack(target + nuisance)
    try:
        engine = Cox(f, country) if cox else Discrete(f, country, model)
        b, cov, eta, status, niter, ridge = _stable_fit(engine, x, pair, len(target))
    except (Unsupported, np.linalg.LinAlgError) as error:
        return [dict(row, status=str(error))]
    row.update(status=status, iterations=niter, nuisance_l2=ridge)
    if status == "ok" and row["min_events_cell"] < 5:
        row.update(status="sparse_cell")

    results = []
    basis = np.eye(len(b))
    # Standardize the first observed interval to the exposed covariate and
    # interval-length distribution. The risk differences are associations.
    pred = expit if model == "logit" else (lambda x: -np.expm1(-np.exp(x.clip(-45, 45))))
    first = (e == 1) & np.isclose(f.time, f.interval)
    if within:
        eta_ref = (eta - x[:, :len(target)] @ b)[first]
        reference = 1000 * pred(eta_ref).mean()
        for k, label in enumerate(labels[1:]):
            active = 1000 * pred(eta_ref + b[k]).mean()
            record = dict(row, level=label, contrast=f"{label} vs {labels[0]}",
                          reference_first_interval_per_1000=reference,
                          level_first_interval_per_1000=active,
                          fewer_first_interval_cases_per_1000=reference-active)
            results.append(_contrast(record, b, cov, basis[k]))
    else:
        for k, label in enumerate(labels):
            v = basis[0] if k == 0 else basis[0] + basis[k]
            record = dict(row, level=label, contrast="exposed vs control")
            if not cox and np.any(first & (level == k)):
                use = first & (level == k)
                p1 = 1000 * pred(eta[use]).mean()
                p0 = 1000 * pred(eta[use] - v@b).mean()
                record.update(adjusted_exposed_first_interval_per_1000=p1,
                              adjusted_control_first_interval_per_1000=p0,
                              adjusted_excess_first_interval_per_1000=p1-p0)
            results.append(_contrast(record, b, cov, v))
            if k > 0:
                interaction = dict(row, term="exposed_x_modifier", level=label,
                                   contrast=f"{label} vs {labels[0]}", measure="ratio_of_OR")
                results.append(_contrast(interaction, b, cov, basis[k]))
    return results


def survival(panel, design, full=True):
    """Return main and supplemental survival results as lists of dictionaries.

    Coefficients and ci_low/ci_high are on the log scale. ratio, ratio_low,
    and ratio_high are exponentiated. Rates and crude excess use the whole
    observed eligible risk set, including countries with no events. n_people
    counts the informative subjects used to estimate each association.
    """
    study = Study(panel)
    main, secondary = [], []
    for endpoint in ENDPOINTS:
        for strict in (False, True):
            risk = study.followup(endpoint, strict)
            row = dict(design=design, outcome=endpoint, window="t_gt_0" if strict else "t_ge_0")
            absolute = study.rates(risk)
            for model in ("Cox_Breslow", "logit", "cloglog"):
                main.extend(_run(study, risk, {**row, **absolute}, model))
            if not full or endpoint == "dep_high_bin":
                continue
            for name in study.mods:
                secondary.extend(_run(study, risk, row, modifier=name))
                if name in CARE:
                    secondary.extend(_run(study, risk, row, modifier=name, within=True))
            for label, members in study.subtypes.items():
                subset = risk.take(members[risk.person])
                record = dict(row, modifier="case_subtype", subtype=label)
                secondary.extend(_run(study, subset, record))
    return main, secondary


def check_numerics():
    """Offline self-test of the solvers against separate, explicit likelihoods.

    This deterministic fixture is confined to memory and never used in the
    analysis. It includes tied failures and multiple country strata.
    """
    from scipy.optimize import minimize

    rng = np.random.default_rng(123)
    n = 1000
    x = rng.normal(size=(n, 3))
    country = np.arange(n) // 250
    t = rng.integers(1, 6, n)
    y = rng.binomial(1, .3, n)
    order = np.lexsort((-t, country))
    x, y, t = x[order], y[order], t[order]
    dt = rng.uniform(1, 3, n)
    f = Followup(np.arange(n), t, dt, t, y)
    checks = {}
    for name in ("Cox_Breslow", "logit", "cloglog"):
        cox = name == "Cox_Breslow"
        engine = Cox(f, country) if cox else Discrete(f, country, name)
        b, _, _, _, _ = _fit(engine, x, np.arange(n)//2, 3)

        def neg_ll(v):
            eta = x @ v[:3]
            if cox:
                ll = 0.
                for c in range(4):
                    for end in range(1, 6):
                        at_risk = (country == c) & (t >= end)
                        events = (country == c) & (t == end) & (y == 1)
                        ll += eta[events].sum() - events.sum() * np.log(np.exp(eta[at_risk]).sum())
                return -ll
            eta += v[3:][country]
            if name == "logit":
                return np.log1p(np.exp(eta)).sum() - y @ eta
            h = dt * np.exp(eta)
            return np.where(y, -np.log1p(-np.exp(-h)), h).sum()

        fit = minimize(neg_ll, np.zeros(3 if cox else 7), method="BFGS")
        checks[name] = float(np.max(np.abs(fit.x[:3] - b)))
        if not checks[name] < 1e-5:
            raise ArithmeticError(f"Likelihood mismatch for {name}")
    return checks


if __name__ == "__main__":
    print(check_numerics())

