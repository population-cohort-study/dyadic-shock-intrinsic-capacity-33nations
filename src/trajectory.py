"""Offline longitudinal analysis for the dyadic study.

Gaussian random-intercept ML and OLS estimate the same fixed-effect equation.
The former uses the inverse and determinant of each compound-symmetric block.
The latter clusters its sandwich at the matched pair (both people, all visits).
Modifiers measured at t0, especially care, describe associations conditional on
post-exposure information. They do not identify effects of interventions.
"""
import numpy as np
import pandas as pd
from scipy import optimize, special, stats
from scipy.sparse import csr_matrix


OUTCOMES = ("ic5_z", "ic5_raw", "ic4_z", "ic4_raw", "ic3_nonbmi_z",
            "cog_z", "loc_z", "phys_cont_z", "psych_z", "psych_cont_z",
            "sens_z", "vit_z")
EVENTS = ("ic5_z", "ic4_z", "psych_cont_z", "phys_cont_z", "cog_z")
HETERO = ("ic4_z", "ic5_z", "psych_cont_z", "phys_cont_z")
PIECE = {"pre_trend": {3: 1}, "acute": {5: 1}, "post_slope": {7: 1},
         "year4": {5: 1, 7: 4}, "year6": {5: 1, 7: 6}}
CRIT = stats.norm.ppf(.975)


def _groups(ids):
    # All slices retain pair -> person -> wave order. This keeps all sums
    # contiguous and permits construction of a sparse aggregation operator.
    starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1, len(ids)]
    return np.diff(starts), starts


def _aggregate(a, starts, weights=None):
    n = len(a)
    op = csr_matrix((np.ones(n) if weights is None else weights,
                     np.arange(n), starts), shape=(len(starts) - 1, n))
    return op @ a


def _random_intercept(x, y, sizes, starts, white):
    """Profile out fixed effects and variance at each variance ratio.

    white.T @ X'X @ white = I on the estimable space. Grouping by the
    number of observed visits avoids refitting at the person-wave level.
    """
    total = np.column_stack((_aggregate(x, starts) @ white,
                             np.add.reduceat(y, starts[:-1])))
    counts = []
    blocks = []
    for size in np.unique(sizes):
        a = total[sizes == size]
        counts.append((size, len(a)))
        blocks.append(a.T @ a)
    sizes, frequencies = np.array(counts).T
    blocks = np.array(blocks)
    n = len(y)
    base = np.eye(white.shape[1] + 1)
    base[-1, :-1] = base[:-1, -1] = (x.T @ y) @ white
    base[-1, -1] = y @ y

    def profile(log1p_ratio, estimates=False):
        ratio = np.expm1(log1p_ratio)
        w = ratio / (1 + ratio * sizes)
        cp = base - np.tensordot(w, blocks, axes=1)
        b = np.linalg.solve(cp[:-1, :-1], cp[:-1, -1])
        sigma2 = (cp[-1, -1] - cp[-1, :-1] @ b) / n
        if estimates:
            var = white @ np.linalg.inv(cp[:-1, :-1]) @ white.T * sigma2
            return white @ b, var, sigma2, sigma2 * ratio
        return n * np.log(max(sigma2, np.finfo(float).tiny)) + (
            frequencies @ np.log1p(sizes * ratio))

    fit = optimize.minimize_scalar(profile, bounds=(0, 16), method="bounded",
                                   options={"xatol": 1e-8})
    if not fit.success or fit.x > 15.999 or not np.isfinite(fit.fun):
        return None
    return profile(0 if profile(0) <= fit.fun else fit.x, True)


def _fit(x, y, person, pair, mixed=False):
    """Return coefficients, covariance, nonestimable directions and diagnostics."""
    n = len(y)
    models = ["ols_pair_cluster"] + (["random_intercept_ml"] if mixed else [])
    if n == 0:
        return {k: (None, None, None, {"status": "no_observations"}) for k in models}
    sizes, persons = _groups(person)
    pair_sizes, pairs = _groups(pair)
    g = len(pair_sizes)
    gram = x.T @ x
    # Scale each column before rank detection, including sparse indicators.
    # A contrast with any component in the null space is left unestimated.
    norms = np.sqrt(gram.diagonal())
    scale = 1 / np.where(norms > 0, norms, 1.)
    vals, vecs = np.linalg.eigh((scale[:, None] * gram) * scale)
    keep = vals > vals[-1] * 1e-11
    rank = int(keep.sum())
    white = scale[:, None] * vecs[:, keep] / np.sqrt(vals[keep])
    null = scale[:, None] * vecs[:, ~keep]
    if null.size:
        null, _ = np.linalg.qr(null, mode="reduced")
    diag = dict(rank=rank, n_columns=x.shape[1], n_clusters=g)
    if n <= rank or g < 2:
        return {k: (None, None, None, dict(diag, status="too_few_clusters_or_df"))
                for k in models}
    bread = white @ white.T
    b = bread @ (x.T @ y)
    scores = _aggregate(x, pairs, y - x @ b)
    var = bread @ (scores.T @ scores) @ bread
    var *= (g / (g - 1)) * ((n - 1) / (n - rank))
    result = {"ols_pair_cluster": (b, var, null, dict(diag, status="ok"))}
    if mixed:
        model = _random_intercept(x, y, sizes, persons, white) if n > len(sizes) else None
        if model is None:
            result["random_intercept_ml"] = (
                None, None, None, dict(diag, status="variance_not_identified"))
        else:
            b, var, residual, intercept = model
            result["random_intercept_ml"] = (b, var, null, dict(
                diag, status="ok", residual_variance=residual,
                person_intercept_variance=intercept))
    return result


def _stats(b, se):
    if not np.isfinite(b + se) or se <= 0:
        return {"status": "undefined_standard_error"}
    z = b / se
    logp = np.log(2) + special.log_ndtr(-abs(z))
    return dict(beta=b, se=se, ci_low=b - CRIT * se, ci_high=b + CRIT * se,
                z=z, p_value=np.exp(logp), log10_p=logp / np.log(10), status="ok")


def _contrast(fit, c):
    b, var, null, diag = fit
    if b is None:
        return diag
    if np.linalg.norm(c @ null) > 1e-7 * np.linalg.norm(c):
        return dict(diag, status="nonestimable")
    se = np.sqrt(max(0, c @ var @ c))
    return {**diag, **_stats(c @ b, se)}


def _attenuation(fit, main, other):
    """Percentage difference in loss, relative to a declining reference group."""
    ref, mod = _contrast(fit, main), _contrast(fit, other)
    if ref["status"] != "ok" or mod["status"] != "ok":
        return {"attenuation_status": "not_estimable"}
    if ref["beta"] >= 0:
        return {"attenuation_status": "reference_not_declining"}
    a, b = ref["beta"], mod["beta"]
    deriv = 100 * (b * main / a**2 - other / a)
    se = np.sqrt(max(0, deriv @ fit[1] @ deriv))
    pct = 100 * (1 - b / a)
    return {"attenuation_pct": pct, "attenuation_se": se,
            "attenuation_ci_low": pct - CRIT * se, "attenuation_ci_high": pct + CRIT * se,
            "attenuation_status": "unstable_reference" if ref["ci_high"] >= 0 else "ok"}


def _adjustment(panel, joint=False):
    """Encode baseline covariates and country effects. Never impute outcomes."""
    columns = []
    first = ~panel.person_uid.duplicated().to_numpy()
    for name in ("age_tm1", "female", "sp_age_tm1", "educ_cat",
                 "wealth_tertile_tm1", "rural_tm1", "ic4_z_tm1", "psych_cont_z_tm1",
                 "phys_cont_z_tm1", "chronic_count_tm1", "soc_active_tm1", "vig_active_tm1"):
        if joint and name in ("soc_active_tm1", "vig_active_tm1"):
            # The two components enter the model through the joint index.
            continue
        a = panel[name].to_numpy(float)
        miss = ~np.isfinite(a)
        for flag in (name + "_missing", name + "_miss", "miss_" + name):
            if flag in panel:
                miss = miss | panel[flag].eq(1).to_numpy()
        if miss.any():
            columns.append(miss)
        if not (~miss).any():
            continue
        if name in ("educ_cat", "wealth_tertile_tm1"):
            columns.extend([a == 2, a == 3])
        elif name in ("female", "rural_tm1", "soc_active_tm1", "vig_active_tm1"):
            columns.append(a == 1)  # missing category represented separately
        else:
            observed = a[first & ~miss]
            if not len(observed) or not observed.std():
                continue
            a = np.where(np.isfinite(a), a, np.median(observed))
            a = (a - observed.mean()) / observed.std()
            columns.append(a)
            if name == "age_tm1":
                columns.append(a * a)
    return np.column_stack(columns).astype(float)


def _counts(person, pair, ex):
    if len(person) == 0:
        return dict(n_obs=0, n_people=0, n_pairs=0, n_exposed=0, n_controls=0)
    first = np.r_[True, person[1:] != person[:-1]]
    n = int(first.sum())
    e = int(ex[first].sum())
    return dict(n_obs=len(person), n_people=n,
                n_pairs=int(1 + np.count_nonzero(pair[1:] != pair[:-1])),
                n_exposed=e, n_controls=n-e)


def _piece_vec(p, term, offset=0):
    c = np.zeros(p)
    for i, value in PIECE[term].items():
        c[i + offset] = value
    return c


class _Panel:
    def __init__(self, panel, design):
        # Sorting makes aggregation independent of the CSV anchor and input order.
        order = np.lexsort((panel.wave.to_numpy(), panel.person_uid.to_numpy(),
                            panel.pair_id.to_numpy()))
        self.design = design
        self.p = panel.iloc[order].reset_index(drop=True)
        self.person = self.p.person_uid.to_numpy()
        self.pair = self.p.pair_id.to_numpy()
        self.ex = self.p.exposed_shock.to_numpy(float)
        self.keep = np.ones(len(order), bool)
        self.time = np.column_stack((np.ones(len(order)), self.p.time_pre,
                                     self.p.post_shock, self.p.time_post))
        self.rel = self.p.rel_wave.to_numpy(int)
        self.cov = _adjustment(self.p)
        self.country = self.p.country_iso.to_numpy()
        self.fe = pd.get_dummies(self.p.country_iso, drop_first=True,
                                 dtype=float).to_numpy()
        idx = np.flatnonzero(self.rel == 0)
        if len(idx) != self.p.person_uid.nunique() or np.any(
                self.person[idx] != self.p.person_uid.unique()):
            raise ValueError("Require exactly one index visit per participant")
        self.i0 = np.repeat(idx, _groups(self.person)[0])
        case = idx[self.ex[idx] == 1]
        if len(case) != self.p.pair_id.nunique() or np.any(
                self.pair[case] != self.p.pair_id.unique()):
            raise ValueError("Require exactly one exposed person per matched pair")
        self.case = np.repeat(case, _groups(self.pair)[0])

    def index(self, var, cases=False):
        return self.p[var].to_numpy(float)[self.case if cases else self.i0]

    def counts(self, mask):
        return _counts(self.person[mask], self.pair[mask], self.ex[mask])

    def basis(self, exposure=None):
        e = self.ex if exposure is None else exposure
        return np.column_stack([v for t in self.time.T for v in (t, e * t)])

    def fits(self, features, outcomes, subset=None, mixed=False, country_fe=True, joint=False):
        subset = self.keep if subset is None else subset
        components = [features, _adjustment(self.p, joint=True) if joint else self.cov]
        if country_fe:
            components.append(self.fe)
        # Slice before stacking in sparse subgroups and single-country fits.
        ids = np.flatnonzero(subset)
        x = np.column_stack([a[ids] for a in components])
        for name in outcomes:
            y = self.p[name].to_numpy(float)
            ok = np.isfinite(y[ids])
            valid = subset & np.isfinite(y)
            data = dict(design=self.design, outcome=name, **self.counts(valid))
            models = _fit(x if ok.all() else x[ok], y[valid], self.person[valid],
                          self.pair[valid], mixed=mixed)
            for kind, fit in models.items():
                yield dict(data, model=kind), fit, x.shape[1], valid

    def piecewise(self, outcomes, subset=None, mixed=False, country_fe=True):
        rows = []
        for head, fit, p, valid in self.fits(self.base, outcomes, subset, mixed, country_fe):
            support = {}
            for t in (4, 6):
                counts = self.counts(valid & (self.time[:, 3] >= t - 1e-8))
                support[f"n_exposed_followed_{t}y"] = counts["n_exposed"]
                support[f"n_controls_followed_{t}y"] = counts["n_controls"]
            for term in PIECE:
                row = {**head, **support, "term": term,
                       **_contrast(fit, _piece_vec(p, term))}
                if term in ("year4", "year6"):
                    t = term[-1]
                    row["extrapolation"] = int(min(
                        support[f"n_{arm}_followed_{t}y"] for arm in ("exposed", "controls")
                    ) == 0)
                rows.append(row)
        return rows

    def event_study(self):
        # Retain earlier visits in a separate nuisance bin to avoid imputing a
        # common trajectory for k<-3 and the actual reference visit k=-1.
        k = self.rel.clip(-4, 3)
        levels = (-4, -3, -2, 0, 1, 2, 3)
        cols = [self.time[:, 0], self.ex]
        for level in levels:
            cols.extend([k == level, self.ex * (k == level)])
        rows = []
        for head, fit, p, valid in self.fits(np.column_stack(cols), EVENTS):
            # Wald test of both displayed pre-index leads, including their covariance.
            leads = [3 + 2 * levels.index(t) for t in (-3, -2)]
            beta, var, null, _ = fit
            if beta is not None and np.linalg.norm(null[leads]) < 1e-7:
                v = var[np.ix_(leads,leads)]
                if np.linalg.matrix_rank(v) == 2:
                    stat = beta[leads] @ np.linalg.solve(v, beta[leads])
                    head.update(pre_joint_chi2=stat, pre_joint_df=2,
                                pre_joint_p=stats.chi2.sf(stat, 2))
            for t in range(-3, 4):
                dims = self.counts(valid & (k == t))
                base = dict(head, rel_wave=t, wave_label="3+" if t == 3 else str(t),
                            n_exposed_at_wave=dims["n_exposed"],
                            n_controls_at_wave=dims["n_controls"])
                if t == -1:
                    rows.append(dict(base, term="reference", status="reference", beta=0.))
                    continue
                c = np.zeros(p)
                c[3 + 2 * levels.index(t)] = 1
                rows.append(dict(base, term="exposed_by_wave", **_contrast(fit, c)))
        return rows

    def modifiers(self):
        external = self.index("external_care_support")
        shared = np.where(external == 1, 1., np.where(
            self.index("sole_spousal_care") == 1, 0., np.nan))
        joint = np.minimum(2, self.index("soc_active_tm1") +
                           self.index("vig_active_tm1") + external)
        binary = ("0", "1")
        yield "external_vs_sole", shared, ("sole", "external"), True
        yield "external_care_support", external, binary, True
        yield "formal_prof_care", self.index("formal_prof_care"), binary, True
        yield "heavy_sole_spousal_caregiver", self.index(
            "heavy_sole_spousal_caregiver"), binary, True
        for name in ("soc_active", "vig_active"):
            yield name + "_tm1", self.index(name + "_tm1"), binary, False
            yield name + "_t0", self.index(name), binary, False
        yield "joint_index", joint, ("0", "1", "2-3"), True
        yield "female", self.index("female"), binary, False
        yield "age_group", (self.index("age_tm1") >= 65).astype(float), ("50-64", "65+"), False
        yield "wealth_tertile_tm1", self.index("wealth_tertile_tm1") - 1, ("1", "2", "3"), False
        region, labels = pd.factorize(self.p.region, sort=True, use_na_sentinel=True)
        yield "region", np.where(region < 0, np.nan, region), tuple(labels), False

    def severity(self):
        """Allow each severity indicator to shift intercept and all time terms."""
        columns = []
        for name in ("sp_adl_count", "shock_adl", "shock_stroke_vasc", "shock_dementia_cog"):
            a = self.index(name)
            miss = np.isnan(a)
            if miss.any():
                columns.append(miss[:, None] * self.time)
            columns.append(np.where(miss, 0., a)[:, None] * self.time)
        return np.column_stack(columns)

    def interactions(self, name, modifier, labels, within=False):
        """Saturated group × exposure × piecewise-time interaction.

        For within-case fits the contrast is the level-minus-reference
        trajectory difference adjusted for spousal disability severity.
        """
        subset = np.isfinite(modifier)
        if within:
            subset &= self.ex == 1
            blocks = [self.time]
            blocks.extend(self.time * (modifier == i)[:, None] for i in range(1, len(labels)))
            blocks.append(self.severity())
        else:
            blocks = [self.base]
            blocks.extend(self.base * (modifier == i)[:, None] for i in range(1, len(labels)))
        rows = []
        for head, fit, p, valid in self.fits(np.column_stack(blocks), HETERO, subset,
                                             joint=name == "joint_index"):
            dims = [self.counts(valid & (modifier == i)) for i in range(len(labels))]
            for i, label in enumerate(labels):
                if within and i == 0:
                    continue
                a = dims[i]
                info = dict(head, modifier=name, level=str(label), reference=str(labels[0]),
                            level_n_exposed=a["n_exposed"], level_n_controls=a["n_controls"],
                            level_n_obs=a["n_obs"], level_n_pairs=a["n_pairs"],
                            reference_n_exposed=dims[0]["n_exposed"],
                            reference_n_controls=dims[0]["n_controls"],
                            severity_adjusted=int(within))
                if within:
                    info["model"] = "ols_exposed_person_cluster"
                for term in PIECE:
                    main = _piece_vec(p, term)
                    if within:
                        delta = np.zeros(p)
                        for j, w in PIECE[term].items():
                            delta[4 * i + j // 2] = w
                        rows.append(dict(info, term=term, contrast="within_exposed_difference",
                                         **_contrast(fit, delta)))
                        continue
                    effect = main if i == 0 else main + _piece_vec(p, term, 8 * i)
                    row = dict(info, term=term, contrast="subgroup_effect", **_contrast(fit, effect))
                    if name == "joint_index" and i > 0 and term in ("acute", "post_slope", "year4", "year6"):
                        row.update(_attenuation(fit, main, effect))
                    rows.append(row)
                    if i > 0:
                        rows.append(dict(info, term=term, contrast="interaction",
                                         **_contrast(fit, effect - main)))
        return rows

    def heterogeneity(self):
        rows = []
        # Assign each matched control its own case's shock subtype. Subtypes
        # overlap. Dose categories exclude cases of indeterminate multiplicity.
        shocks = {k: self.index(k, True) for k in (
            "shock_adl", "shock_stroke_vasc", "shock_dementia_cog")}
        if "multi_domain_shock" in self.p:
            multi = self.index("multi_domain_shock", True)
        else:
            multi = (np.nansum(list(shocks.values()), axis=0) >= 2).astype(float)
        for level, mask in [(k, v == 1) for k, v in shocks.items()] + [
                ("single", multi == 0), ("multiple", multi == 1)]:
            modifier = "shock_load" if level in ("single", "multiple") else "shock_subtype"
            for row in self.piecewise(HETERO, subset=mask):
                rows.append(dict(row, modifier=modifier, level=level,
                                 contrast="case_subtype_matched_subset"))
        for name, m, labels, care in self.modifiers():
            rows.extend(self.interactions(name, m, labels))
            if care:
                rows.extend(self.interactions(name, m, labels, within=True))
        return rows

    def countries(self):
        country_rows = []
        # Numeric categorical adjustments may be constant in a country.
        # The rank check suppresses only contrasts that cannot be identified.
        for iso in sorted(self.p.country_iso.unique()):
            mask = self.country == iso
            info = self.p.iloc[np.argmax(mask)]
            head = dict(country_iso=iso, country_name=info.country_name,
                        cohort=info.cohort, region=info.region, scope="country")
            sample = self.counts(mask)
            names = ("ic4_z", "ic5_z") if self.p.ic5_z[mask].notna().any() else ("ic4_z",)
            for row in self.piecewise(names, mask, country_fe=False):
                country_rows.append(dict(row, **head, sample_pairs=sample["n_pairs"],
                                         sample_people=sample["n_people"],
                                         sample_visits=sample["n_obs"]))
            # With only two fielded waves, a pre-slope and a t0 step cannot
            # be separated. Keep the two-period change as its own estimand.
            for name in names:
                row = self.paired_change(mask, name)
                country_rows.append(dict(row, **head, sample_pairs=sample["n_pairs"],
                                         sample_people=sample["n_people"],
                                         sample_visits=sample["n_obs"]))
        pooled = []
        d = pd.DataFrame(country_rows)
        for (outcome, term), block in d.groupby(["outcome", "term"]):
            for region, part in [("All", block), *block.groupby("region")]:
                ok = part[part.status == "ok"]
                if term in ("year4", "year6"):
                    ok = ok[ok.extrapolation == 0]
                row = dict(design=self.design, scope="pooled", outcome=outcome, term=term,
                           region=region, model="DL_random_effects", n_countries=len(ok),
                           n_countries_available=len(part), n_exposed=int(ok.n_exposed.sum()),
                           n_controls=int(ok.n_controls.sum()), n_people=int(ok.n_people.sum()),
                           n_pairs=int(ok.n_pairs.sum()), n_obs=int(ok.n_obs.sum()))
                if len(ok) >= 2:
                    row.update(_dl(ok.beta.to_numpy(float), ok.se.to_numpy(float)))
                else:
                    row.update(status="fewer_than_two_estimable_countries")
                pooled.append(row)
        return country_rows + pooled

    def paired_change(self, mask, name):
        keep = mask & np.isin(self.rel, (-1, 0))
        d = self.p.loc[keep, ["pair_id", "exposed_shock", "rel_wave", name]]
        # Exactly four observed outcome values are required for a complete
        # pair. The standard error is the SE of independent pair differences.
        d = d.pivot(index="pair_id", columns=["exposed_shock", "rel_wave"],
                    values=name).dropna()
        n = len(d) if d.shape[1] == 4 else 0
        row = dict(design=self.design, model="paired_change", term="did_tm1_to_t0",
                   outcome=name, n_obs=4*n, n_pairs=n, n_people=2*n,
                   n_exposed=n, n_controls=n)
        if n < 2:
            return dict(row, status="fewer_than_two_complete_pairs")
        delta = (d[1, 0] - d[1, -1]) - (d[0, 0] - d[0, -1])
        effect, se = delta.mean(), delta.std(ddof=1) / np.sqrt(n)
        if not se > 0:
            return dict(row, beta=effect, status="zero_variance")
        critical = stats.t.ppf(.975, n-1)
        return dict(row, beta=effect, se=se, t_stat=effect/se, df=n-1,
                    p_value=2*stats.t.sf(abs(effect/se), n-1), ci_low=effect-critical*se,
                    ci_high=effect+critical*se, status="ok")


def _dl(beta, se):
    w = 1 / se**2
    df = len(w) - 1
    q = w @ (beta - np.average(beta, weights=w))**2
    tau2 = max(0, (q - df) / (w.sum() - w @ w / w.sum()))
    wr = 1 / (se**2 + tau2)
    return dict(Q=q, Q_df=df, Q_p=stats.chi2.sf(q, df), tau2=tau2,
                I2_pct=max(0, (q-df) / q * 100) if q > 0 else 0,
                **_stats(np.average(beta, weights=wr), np.sqrt(1 / wr.sum())))


def trajectories(panel, design, full=True):
    """Return table 2, event study, table 4 and country/pooled rows."""
    source = _Panel(panel, design)
    source.base = source.basis()
    main = source.piecewise(OUTCOMES, mixed=True)
    if not full:
        return main, [], [], []
    return main, source.event_study(), source.heterogeneity(), source.countries()


def check_numerics():
    """Compare production fits with dense GLS and a direct pair sandwich.

    A deterministic in-memory test uses unequal numbers of visits. It never
    enters the observed-data analysis. Values returned are maximum absolute
    differences for each coefficient vector, covariance matrix or variance.
    """
    rng = np.random.default_rng(88)
    person = np.repeat(np.arange(16), rng.integers(2, 6, 16))
    n = len(person)
    pair = person // 2
    x = np.column_stack((np.ones(n), rng.normal(size=(n, 4))))
    y = x @ rng.normal(size=x.shape[1]) + rng.normal(size=16)[person] + rng.normal(size=n)
    models = _fit(x, y, person, pair, mixed=True)
    same_person = person[:, None] == person[None, :]

    def dense(ratio, estimates=False):
        v = np.eye(n) + ratio * same_person
        w = np.linalg.inv(v)
        bread = np.linalg.inv(x.T @ w @ x)
        beta = bread @ x.T @ w @ y
        residual = y - x @ beta
        sigma2 = residual @ w @ residual / n
        if estimates:
            return beta, sigma2 * bread, sigma2, sigma2 * ratio
        return n * np.log(sigma2) + np.linalg.slogdet(v)[1]

    best = optimize.minimize_scalar(dense, method="bounded", bounds=(0., 50.),
                                    options={"xatol": 1e-9})
    if not best.success or best.x > 49.99:
        raise ArithmeticError("Dense reference ML did not converge")
    ref, cov, sigma2, tau2 = dense(best.x, True)
    b, var, _, info = models["random_intercept_ml"]
    checks = dict(random_intercept_ml_beta=float(np.max(abs(ref-b))),
                  random_intercept_ml_covariance=float(np.max(abs(cov-var))),
                  residual_variance=float(abs(sigma2-info["residual_variance"])),
                  person_intercept_variance=float(abs(tau2-info["person_intercept_variance"])))

    ref = np.linalg.lstsq(x, y, rcond=None)[0]
    residual = y - x @ ref
    bread = np.linalg.inv(x.T @ x)
    meat = np.outer(residual, residual) * (pair[:, None] == pair[None, :])
    cov = bread @ x.T @ meat @ x @ bread * (n-1)/(n-x.shape[1]) * 8/7
    b, var, _, _ = models["ols_pair_cluster"]
    checks.update(ols_pair_cluster_beta=float(np.max(abs(ref-b))),
                  ols_pair_cluster_covariance=float(np.max(abs(cov-var))))
    for key, error in checks.items():
        if not error < (1e-10 if key.startswith("ols_") else 1e-5):
            raise ArithmeticError(f"Numerical mismatch for {key}: {error}")
    return checks


if __name__ == "__main__":
    print(check_numerics())
