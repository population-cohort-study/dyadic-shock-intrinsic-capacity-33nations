"""Local extensions for precision, outcome decomposition and attrition in A_never.

The analytic inputs are read-only. No rows or identifying keys are returned.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit

import survival
import trajectory
from run_primary_analyses import network

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'data_clean'
RES = ROOT / 'results'
Z = stats.norm.ppf(.975)
DX = ['hypertension', 'diabetes', 'heart', 'stroke']


def _delta(study, outcome, strict, ref):
    """Reconstruct the fitted model including unprofiled country intercepts.

    Keep the exposed first-interval covariate distribution fixed. The gradient
    differentiates both predicted risks w.r.t. *all* model parameters.
    """
    f = study.followup(outcome, strict)
    country = study.country[f.person]
    counts = np.bincount(country)
    events = np.bincount(country, weights=f.event)
    f = f.take(((events > 0) & (events < counts))[country])
    f = f.take(np.argsort(study.country[f.person], kind='stable'))
    i = f.person
    e = study.e[i]
    pair = study.pair[i]
    model = survival.Discrete(f, study.country[i], 'logit')
    x = np.column_stack([e, *[v[i] for v in study.adjust.values()],
                         *[f.wave == w for w in np.unique(f.wave)[1:]], np.log(f.interval)])
    b, vc, eta, status, _, ridge = survival._stable_fit(model, x, pair, 1)
    assert status == 'ok' and len(i) == ref.n_obs
    keep = survival._columns(model.state(x, np.zeros(x.shape[1]), model.intercepts)[2], 1)
    design = np.column_stack([x[:, keep], np.eye(len(model.starts))[model.group]])
    p = expit(eta)
    info = design.T @ (design * (p * (1-p))[:, None])
    # The same nuisance-only penalty as survival._stable_fit. Neither the
    # exposure coefficient nor the country intercepts receive a penalty.
    info[np.arange(1, len(keep)), np.arange(1, len(keep))] += ridge
    bread = np.linalg.inv(info)
    sums = np.zeros((int(pair.max())+1, design.shape[1]))
    np.add.at(sums, pair, design * (f.event - p)[:, None])
    n, k = design.shape
    g = len(np.unique(pair))
    vcov = bread @ (sums.T @ sums) @ bread.T * g/(g-1) * (n-1)/(n-k)
    # Check the full sandwich against both the profiled solver and its
    # reference exposure coefficient and standard error.
    np.testing.assert_allclose([vcov[0, 0], b[0], np.sqrt(vc[0, 0])],
                               [vc[0, 0], ref.beta, ref.se], rtol=1e-7)
    first = (e == 1) & np.isclose(f.time, f.interval)
    assert first.sum() == len(np.unique(i[e == 1]))
    x1 = design[first]
    x0 = x1.copy()
    x0[:, 0] = 0.
    p1, p0 = p[first], expit(eta[first] - b[0])
    estimate = 1000 * (p1 - p0).mean()
    np.testing.assert_allclose(estimate, ref.adjusted_excess_first_interval_per_1000, atol=1e-7)
    gradient = 1000 * ((p1 * (1-p1)) @ x1 - (p0 * (1-p0)) @ x0) / len(p1)
    se = np.sqrt(gradient @ vcov @ gradient)
    lengths = f.interval[first]
    return dict(estimate=estimate, low=estimate-Z*se, high=estimate+Z*se, se=se,
                p_value=2*stats.norm.sf(abs(estimate/se)), n_exposed=len(p1),
                n_people=len(np.unique(i)), n_pairs=g, n_intervals=n,
                exposed=1000*p1.mean(), control=1000*p0.mean(),
                first_interval_min=lengths.min(), first_interval_median=np.median(lengths),
                first_interval_max=lengths.max(), nuisance_l2=ridge)


def excess(x):
    study = survival.Study(x)
    table = pd.read_csv(RES/'table3_incident_multimorbidity_cox_logit.csv')
    table = table.query("design == 'A_never' and model == 'logit'").set_index(['outcome', 'window'])
    out = {}
    for endpoint in ['cmpm_broad_bin', 'cmpm_strict_bin', 'cmm3_bin']:
        for strict, window in [(True, 'gt'), (False, 'ge')]:
            ref = table.loc[(endpoint, f't_{window}_0')]
            out[f'{endpoint}_{window}0'] = _delta(study, endpoint, strict, ref)
    return out


def _stratum(block, state):
    from complete_record_and_meta import cox_pair_clustered as cox, END
    # Reuse the reference Model 3 implementation on the post-index time scale.
    d = block.copy()
    for suffix in ['_years', '_event']:
        d[END+suffix] = d['cmpm_broad_bin_gt0'+suffix]
    row = dict(state=state, n=len(d), events=int(d[END+'_event'].sum()))
    for arm, label in [(1, 'exposed'), (0, 'control')]:
        a = d[d.exposed_shock.eq(arm)]
        n, events, py = len(a), int(a[END+'_event'].sum()), a[END+'_years'].sum()
        row.update({f'n_{label}': n, f'events_{label}': events,
                    f'person_years_{label}': py, f'rate_{label}_per_1000_py': 1000*events/py})
    if state != 'Indeterminate':
        fitted = cox(d, state)
        assert row['n'] == fitted['n'] and row['events'] == fitted['events']
        row.update(fitted)
    return row


def strata(x, b):
    idx = x.loc[x.rel_wave.eq(0), ['person_uid', *DX, 'dep_high_bin', 'cmpm_broad_bin']]
    d = b[b.cmpm_broad_bin_gt0_event.notna()].drop(columns=DX).merge(
        idx, on='person_uid', validate='1:1')
    assert len(d) == 9266 and d.cmpm_broad_bin.eq(0).all() and d.dep_high_bin.notna().all()
    no = d[DX].eq(0).all(axis=1)
    yes = d[DX].eq(1).any(axis=1)
    high = d.dep_high_bin.eq(1)
    assert no[high].all()
    blocks = [(no & ~high, 'Neither'), (yes, 'Diagnosis only'), (high, 'Symptoms only'),
              (~(no | yes), 'Indeterminate')]
    out = [_stratum(d[mask], label) for mask, label in blocks]
    assert sum(row['n'] for row in out) == 9266 and sum(row['events'] for row in out) == 1428
    return out


def _scored_visits(x, source):
    """Reproduce the first eligible interview reference in each original cohort."""
    baseline = source[source.eligible_baseline.eq(1)].sort_values('wave').drop_duplicates('person_uid')
    scored = {}
    for name in ('ic4', 'ic5'):
        def score(d):
            raw = d.loc_pts + d.vit_pts + d.sens_pts
            return raw if name == 'ic4' else raw + d.cog_pts

        full = baseline.groupby('cohort')[name+'_raw']
        residual = score(baseline).groupby(baseline.cohort)
        full_sd = x.cohort.map(full.std())
        full_mu = x.cohort.map(full.mean())
        residual_sd = x.cohort.map(residual.std())
        residual_mu = x.cohort.map(residual.mean())
        raw = score(x)
        valid = x[name+'_z'].notna()
        np.testing.assert_allclose((x[name+'_raw']-full_mu)/full_sd, x[name+'_z'],
                                   atol=1.e-7, equal_nan=True)
        np.testing.assert_allclose((raw+x.psych_pts)[valid], x.loc[valid, name+'_raw'], atol=1.e-7)
        # Keep the support of the parent score identical for the decomposition.
        # If mood is missing but every residual component is observed, also
        # retain this visit for a separate availability check.
        scaled = (raw-residual_mu)/full_sd
        scored[name+'_original'] = scaled.where(valid)
        scored[name+'_own'] = ((raw-residual_mu)/residual_sd).where(valid)
        scored[name+'_mood'] = ((x.psych_pts-full_mu+residual_mu)/full_sd).where(valid)
        scored[name+'_available'] = scaled
        np.testing.assert_allclose(scored[name+'_original'] + scored[name+'_mood'],
                                   x[name+'_z'], atol=1.e-7, equal_nan=True)
    return pd.concat([x, pd.DataFrame(scored)], axis=1), list(scored)


def residuals(x, source):
    panel, outcomes = _scored_visits(x, source)
    obj = trajectory._Panel(panel, 'A_never')
    obj.base = obj.basis()
    table = pd.DataFrame(obj.piecewise(outcomes))
    table[['outcome', 'scale']] = table.outcome.str.split('_', expand=True)
    primary = pd.read_csv(RES/'table2_piecewise_lmm_trajectories.csv')
    primary = primary.query("design == 'A_never' and model == 'ols_pair_cluster'")
    for name in ('ic4', 'ic5'):
        d = table[table.outcome.eq(name)].pivot(index='term', columns='scale', values='beta')
        full = primary[primary.outcome.eq(name+'_z')].set_index('term')
        np.testing.assert_allclose(d.original + d.mood, full.loc[d.index, 'beta'], atol=1.e-8)
    keys = ['outcome', 'scale', 'term', 'n_obs', 'n_people', 'n_pairs', 'beta', 'se',
            'ci_low', 'ci_high', 'p_value']
    return (table[table.scale.isin(['original', 'own'])][keys].to_dict('records'),
            table[table.scale.isin(['mood', 'available'])][keys].to_dict('records'))


def complete_pairs(x, components):
    """Require both arms to be observed at the identical post-index time."""
    out = []
    for outcome in ['ic4_z', 'ic5_z']:
        d = x[x[outcome].notna()]
        keys = ['pair_id', 'exposed_shock']
        pre = d[d.rel_wave.isin([-1, 0])].pivot(index=keys, columns='rel_wave', values=outcome)
        pre = pre.dropna().rename(columns={-1: 'baseline', 0: 'index_value'})
        follow = d.loc[d.rel_time_yrs.between(6., 7.), keys+['rel_time_yrs', outcome, 'country_iso']]
        valid = follow.join(pre, on=keys, how='inner')
        valid['change'] = valid[outcome] - valid.baseline
        change = valid.pivot(index=['pair_id', 'rel_time_yrs', 'country_iso'],
                             columns='exposed_shock', values='change').dropna()
        pair = change.index.get_level_values('pair_id')
        assert pair.is_unique
        delta = change[1] - change[0]
        groups = components.loc[pair].to_numpy()
        g = len(np.unique(groups))
        deviations = (delta - delta.mean()).groupby(groups).sum()
        se = np.sqrt(g/(g-1) * (deviations**2).sum()) / len(delta)
        out.append(dict(outcome=outcome, n_pairs=len(pair), n_clusters=g,
                        n_countries=change.index.get_level_values('country_iso').nunique(),
                        mean_exposed=change[1].mean(), mean_control=change[0].mean(),
                        **trajectory._stats(delta.mean(), se)))
    return out


def read_source():
    cols = ['person_uid', 'spouse_uid', 'cohort', 'country_iso', 'wave', 'survey_order',
            'eligible_baseline', 'loc_pts', 'vit_pts', 'sens_pts', 'cog_pts', 'ic4_raw', 'ic5_raw']
    return pd.read_csv(DATA/'dyadic_unmatched_person_wave_33countries.csv', usecols=cols)



def _status_frame(c, matched):
    """Recreate the six original rank-based keys, including non-interviews."""
    from harmonize import RAW, WAVES
    path = RAW/c/'extract.csv'
    key = pd.read_csv(path, nrows=0).columns[0]
    d = pd.read_csv(path, usecols=lambda k: k == key or k.lower().endswith(('iwstat', 'mstat')),
                    dtype={'hrs_person_id': str, 'merge_id': str}, low_memory=False)
    d.columns = d.columns.str.lower()
    ids = d.iloc[:, 0] if c == 'SHARE' else d.iloc[:, 0].astype('int64')
    d.index = ids.rank(method='dense').astype('int64') + (list(WAVES).index(c)+1)*1_000_000
    d = d.loc[pd.unique(matched[['person_uid', 'spouse_uid']].to_numpy().ravel())]
    first, years = WAVES[c]
    rows = []
    for wave in range(first, first + len(years)):
        cols = [f'r{wave}iwstat', f's{wave}iwstat', f'r{wave}mstat']
        a = d[cols].copy()
        a.columns = ['rstatus', 'sstatus', 'marital']
        a['person_uid'] = a.index
        a['wave'] = wave
        rows.append(a)
    return pd.concat(rows, ignore_index=True).set_index(['person_uid', 'wave'])


def observation(x, source):
    """Follow the original two members through the next *fielded* wave.

    Classify the first unsupported interview after the final linked visit.
    Do not retrospectively ascribe nonresponse to a death recorded later.
    """
    statuses = pd.concat([_status_frame(c, g) for c, g in x.groupby('cohort')])
    assert statuses.index.is_unique
    x0 = x.loc[x.rel_wave.eq(0), ['person_uid', 'spouse_uid', 'cohort', 'country_iso',
                                  'exposed_shock', 'survey_order']].copy()
    x0['last'] = x0.person_uid.map(x.groupby('person_uid').survey_order.max())
    schedule = source[['country_iso', 'survey_order', 'wave']].drop_duplicates()
    lookup = schedule.set_index(['country_iso', 'survey_order']).wave
    final = x0.country_iso.map(schedule.groupby('country_iso').survey_order.max())
    x0['index'] = np.where(x0.survey_order.eq(final), 'final', 'earlier')
    links = source.set_index(['person_uid', 'wave']).spouse_uid
    assert links.index.is_unique and lookup.index.is_unique

    def classify(order):
        a = x0.copy()
        wave = lookup.reindex(pd.MultiIndex.from_arrays([a.country_iso, order])).to_numpy()
        own = pd.MultiIndex.from_arrays([a.person_uid, wave])
        other = pd.MultiIndex.from_arrays([a.spouse_uid, wave])
        r = statuses.reindex(own).set_axis(a.index)
        s = statuses.reindex(other).set_axis(a.index)
        own_link = links.reindex(own).set_axis(a.index)
        other_link = links.reindex(other).set_axis(a.index)
        change = ((own_link.notna() & own_link.ne(a.spouse_uid)) |
                  (other_link.notna() & other_link.ne(a.person_uid)))
        a['spouse_death'] = (s.rstatus.isin([5, 6]) | r.sstatus.isin([5, 6]) | r.marital.eq(7))
        a['respondent_death'] = (r.rstatus.isin([5, 6]) | s.sstatus.isin([5, 6]) | s.marital.eq(7))
        a['separation'] = (change | r.marital.isin([4, 5, 8]) | s.marital.isin([4, 5, 8]))
        a['elsa9'] = a.cohort.eq('ELSA') & (wave > 6) & (r.rstatus.eq(9) | s.rstatus.eq(9))
        a['administrative'] = order.gt(final)
        assert np.array_equal(np.isnan(wave), a.administrative.to_numpy())
        a['intact'] = own_link.eq(a.spouse_uid)
        a['both_deaths'] = a.respondent_death & a.spouse_death
        priority = ['administrative', 'spouse_death', 'respondent_death', 'separation', 'elsa9']
        a['exit'] = np.select([a[k] for k in priority], priority, default='loss')
        return a.set_index('person_uid')

    end = classify(x0['last'] + 1)
    first = classify(x0.survey_order + 1)
    return end, first


def exit_counts(end):
    rows = []
    labels = ['administrative', 'spouse_death', 'respondent_death', 'separation', 'elsa9', 'loss']
    for (arm, index), d in end.groupby(['exposed_shock', 'index'], sort=False):
        counts = d.exit.value_counts().reindex(labels, fill_value=0).to_dict()
        assert sum(counts.values()) == len(d)
        rows.append(dict(arm='exposed' if arm else 'control', index=index, n=len(d),
                         both_deaths=int(d.both_deaths.sum()), **counts))
    assert len(rows) == 4 and sum(row['n'] for row in rows) == 22252
    return sorted(rows, key=lambda r: (r['index'] == 'earlier', r['arm'] == 'control'))



def adl_persistence(x, first, components):
    """Compare only index partnerships observed intact at both +1 and +2."""
    idx = x[x.rel_wave.eq(0) & x.exposed_shock.eq(1) & x.shock_adl.eq(1)].copy()
    one = x[x.rel_wave.eq(1)].set_index('person_uid')
    two = x[x.rel_wave.eq(2)].set_index('person_uid')
    idx['adl'] = idx.person_uid.map(one.sp_adl_count)
    idx['exit'] = idx.person_uid.map(first.exit)
    observed = idx.person_uid.isin(one.index)
    dead = idx.exit.eq('spouse_death')
    assert not (observed & dead).any()
    counts = dict(n=len(idx), resolved=int(idx.adl.eq(0).sum()),
                  persistent=int(idx.adl.ge(1).sum()), spouse_death=int(dead.sum()),
                  unobserved=int((idx.adl.isna() & ~dead).sum()),
                  linked_adl_missing=int((observed & idx.adl.isna()).sum()),
                  both_deaths=int(first.loc[idx.person_uid, 'both_deaths'].sum()))
    assert sum(counts[k] for k in ['resolved', 'persistent', 'spouse_death', 'unobserved']) == len(idx)
    remaining = idx[~observed & ~dead].exit.value_counts().to_dict()
    assert sum(remaining.values()) + counts['linked_adl_missing'] == counts['unobserved']
    idx = idx[idx.adl.notna() & idx.person_uid.isin(two.index)].copy()
    idx['group'] = idx.pair_id.map(components)
    idx = idx.sort_values('group')
    for visit in [one, two]:
        status = visit.loc[idx.person_uid]
        for col in ['spouse_uid', 'spell', 'couple_id']:
            assert np.array_equal(status[col].to_numpy(), idx[col].to_numpy())
        assert status.linked.eq(1).all() and status.iwstat.eq(1).all() and status.sp_iwstat.eq(1).all()
    changes = []
    for outcome in ['ic4_z', 'psych_cont_z']:
        delta = idx.person_uid.map(two[outcome]) - idx[outcome+'_tm1']
        d = idx[delta.notna()]
        y = delta[delta.notna()].to_numpy()
        persistent = d.adl.ge(1).to_numpy()
        z = np.column_stack([np.ones(len(y)), persistent, trajectory._adjustment(d),
                             pd.get_dummies(d.country_iso, drop_first=True, dtype=float)])
        fit = trajectory._fit(z, y, d.person_uid.to_numpy(), d.group.to_numpy())['ols_pair_cluster']
        estimate = trajectory._contrast(fit, np.eye(z.shape[1])[1])
        assert estimate['status'] == 'ok'
        changes.append(dict(outcome=outcome, n_persistent=int(persistent.sum()),
                            n_resolved=int((~persistent).sum()), mean_persistent=y[persistent].mean(),
                            mean_resolved=y[~persistent].mean(), **estimate))
    return dict(**counts, no_linked_observation=remaining, changes=changes, intact_two=len(idx))


def _ols_stratum(df):
    y = df['delta_ic4_z'].to_numpy(float)
    X = np.column_stack([np.ones(len(df)), df['exposed_shock'], df['age_tm1'],
                         df['chronic_count_tm1_cln'], df['rural_tm1_cln']]).astype(float)
    keep = [0, 1] + [j for j in range(2, X.shape[1]) if X[:, j].std() > 0]
    X = X[:, keep]
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    dof = len(y) - X.shape[1]
    s2 = (res @ res) / dof
    se = np.sqrt(s2 * np.linalg.inv(X.T @ X)[1, 1])
    tcrit = stats.t.ppf(.975, dof)
    return dict(n=len(y), beta=float(beta[1]), low=float(beta[1]-tcrit*se),
                high=float(beta[1]+tcrit*se), p_value=float(2*stats.t.sf(abs(beta[1]/se), dof)))


def _ols_interaction(df, col, levels):
    y = df['delta_ic4_z'].to_numpy(float)
    e = df['exposed_shock'].to_numpy(float)
    dummies = [df[col].eq(v).to_numpy(float) for v in levels[1:]]
    covs = [df['age_tm1'].to_numpy(float), df['chronic_count_tm1_cln'].to_numpy(float),
            df['rural_tm1_cln'].to_numpy(float)]
    covs = [c for c in covs if c.std() > 0]
    X_red = np.column_stack([np.ones(len(y)), e, *dummies, *covs])
    X_full = np.column_stack([X_red, *[e * d for d in dummies]])
    rss_r = ((y - X_red @ np.linalg.lstsq(X_red, y, rcond=None)[0])**2).sum()
    rss_f = ((y - X_full @ np.linalg.lstsq(X_full, y, rcond=None)[0])**2).sum()
    return float(stats.chi2.sf(max(0., len(y) * np.log(rss_r / rss_f)), len(dummies)))


def _efron_cox(df, X):
    from scipy.optimize import minimize
    t = df['cmpm_broad_bin_ge0_years'].to_numpy(float)
    ev = df['cmpm_broad_bin_ge0_event'].to_numpy(int)
    order = np.argsort(-t, kind='stable')
    t, ev, X = t[order], ev[order], X[order].astype(float)
    keep = [0] + [j for j in range(1, X.shape[1]) if X[:, j].std() > 0]
    X = X[:, keep]
    mu = X.mean(0)
    sd = np.where(X.std(0) > 0, X.std(0), 1.)
    Xs = (X - mu) / sd
    groups = [(np.flatnonzero(t >= ut)[-1], np.flatnonzero((t == ut) & (ev == 1)))
              for ut in np.unique(t[ev == 1])[::-1]]

    def nll_grad(beta):
        eta = Xs @ beta
        w = np.exp(eta)
        cw = np.cumsum(w)
        cwx = np.cumsum(w[:, None] * Xs, axis=0)
        ll = 0.
        g = np.zeros_like(beta)
        for end, f_idx in groups:
            m = len(f_idx)
            S0, S1 = cw[end], cwx[end]
            D0 = w[f_idx].sum()
            D1 = (w[f_idx, None] * Xs[f_idx]).sum(0)
            ll += eta[f_idx].sum()
            g += Xs[f_idx].sum(0)
            for l in range(m):
                frac = l / m
                denom = S0 - frac * D0
                ll -= np.log(denom)
                g -= (S1 - frac * D1) / denom
        return -ll, -g

    res = minimize(lambda z: nll_grad(z)[0], np.zeros(Xs.shape[1]),
                   jac=lambda z: nll_grad(z)[1], method='BFGS', options={'gtol': 1e-11})
    eps = 1e-6
    H = np.zeros((Xs.shape[1], Xs.shape[1]))
    for j in range(Xs.shape[1]):
        step = np.zeros(Xs.shape[1]); step[j] = eps
        H[:, j] = (nll_grad(res.x + step)[1] - nll_grad(res.x - step)[1]) / (2 * eps)
    cov = np.linalg.inv(H) / np.outer(sd, sd)
    beta = res.x / sd
    return float(-res.fun), beta, cov


def _cox_stratum(df):
    d = df[df['cmpm_broad_bin_ge0_event'].notna()]
    X = d[['exposed_shock', 'age_tm1', 'chronic_count_tm1_cln', 'ic4_z_tm1', 'rural_tm1_cln']].to_numpy(float)
    _, beta, cov = _efron_cox(d, X)
    se = float(np.sqrt(cov[0, 0]))
    b0 = float(beta[0])
    events_arm = d.groupby('exposed_shock')['cmpm_broad_bin_ge0_event'].sum()
    return dict(n=len(d), events=int(d['cmpm_broad_bin_ge0_event'].sum()),
                min_events=int(min(events_arm.get(0, 0), events_arm.get(1, 0))),
                hr=float(np.exp(b0)), low=float(np.exp(b0 - Z*se)),
                high=float(np.exp(b0 + Z*se)), p_value=float(2*stats.norm.sf(abs(b0/se))))


def _cox_interaction(df, col, levels):
    d = df[df['cmpm_broad_bin_ge0_event'].notna()]
    e = d['exposed_shock'].to_numpy(float)
    dummies = [d[col].eq(v).to_numpy(float) for v in levels[1:]]
    base_cov = d[['age_tm1', 'chronic_count_tm1_cln', 'ic4_z_tm1', 'rural_tm1_cln']].to_numpy(float)
    X_red = np.column_stack([e, *dummies, base_cov])
    X_full = np.column_stack([X_red, *[e * dm for dm in dummies]])
    ll_r, _, _ = _efron_cox(d, X_red)
    ll_f, _, _ = _efron_cox(d, X_full)
    return float(stats.chi2.sf(max(0., 2 * (ll_f - ll_r)), len(dummies)))


def observed_subgroups(x, b):
    """Separate observed modifier levels from missing records and compute likelihood-ratio interaction tests."""
    import json
    raw_base = pd.read_csv(DATA/'dyadic_matched_baseline_t0_survival_33countries.csv',
                           usecols=['person_uid', 'educ_cat', 'wealth_tertile_tm1', 'soc_active_tm1'])
    t0_vig = x.loc[x.rel_wave.eq(0), ['person_uid', 'vig_active']].set_index('person_uid')['vig_active']
    m = b.merge(raw_base.rename(columns={'educ_cat': 'educ_raw', 'wealth_tertile_tm1': 'wealth_raw',
                                         'soc_active_tm1': 'soc_raw'}), on='person_uid', validate='1:1')
    m['vig_t0_raw'] = m['person_uid'].map(t0_vig)
    specs = [
        ('female', 'female', 'Sex', [(0, 'Men'), (1, 'Women')]),
        ('age_65plus', 'age_65plus', 'Age (years)', [(0, '50–64'), (1, '≥65')]),
        ('educ_raw', 'educ_cat_cln', 'Education', [(1, 'Lower'), (2, 'Upper secondary'), (3, 'Tertiary')]),
        ('wealth_raw', 'wealth_tertile_tm1_cln', 'Wealth', [(1, 'Lowest'), (2, 'Middle'), (3, 'Highest')]),
        ('soc_raw', 'soc_active_tm1_cln', 'Social activity (t−1)', [(0, 'Inactive'), (1, 'Active')]),
        ('vig_t0_raw', 'vig_active_t0_cln', 'Vigorous activity (t0)', [(0, 'Inactive'), (1, 'Active')]),
    ]
    rows = []
    summary = []
    for raw_col, cln_col, caption, levels in specs:
        vals = [v for v, _ in levels]
        known_df = m[m[raw_col].isin(vals)]
        miss_df = m[m[raw_col].isna()]
        assert len(known_df) + len(miss_df) == len(m) == 22252
        p_ic4_known = _ols_interaction(known_df[known_df.delta_ic4_z.notna()], raw_col, vals)
        p_cox_known = _cox_interaction(known_df, raw_col, vals)
        p_ic4_cln = _ols_interaction(m[m.delta_ic4_z.notna()], cln_col, vals)
        p_cox_cln = _cox_interaction(m, cln_col, vals)
        if len(miss_df) == 0:
            np.testing.assert_allclose([p_ic4_known, p_cox_known], [p_ic4_cln, p_cox_cln], rtol=1e-7)
        level_records = []
        for code, label in levels:
            sub_k = known_df[known_df[raw_col].eq(code)]
            ic4_k = _ols_stratum(sub_k[sub_k.delta_ic4_z.notna()])
            cox_k = _cox_stratum(sub_k)
            sub_c = m[m[cln_col].eq(code)]
            ic4_c = _ols_stratum(sub_c[sub_c.delta_ic4_z.notna()])
            cox_c = _cox_stratum(sub_c)
            rec = dict(modifier=cln_col, caption=caption, code=str(code), level=label, is_missing=0,
                       known_n_ic4=ic4_k['n'], ic4_beta=ic4_k['beta'], ic4_low=ic4_k['low'],
                       ic4_high=ic4_k['high'], ic4_p=ic4_k['p_value'], ic4_p_int=p_ic4_known,
                       known_n_cmpm=cox_k['n'], cmpm_events=cox_k['events'], cmpm_min_events=cox_k['min_events'],
                       cmpm_hr=cox_k['hr'], cmpm_low=cox_k['low'], cmpm_high=cox_k['high'],
                       cmpm_p=cox_k['p_value'], cmpm_p_int=p_cox_known,
                       fixed_n_ic4=ic4_c['n'], fixed_ic4_beta=ic4_c['beta'], fixed_ic4_p_int=p_ic4_cln,
                       fixed_n_cmpm=cox_c['n'], fixed_cmpm_events=cox_c['events'],
                       fixed_cmpm_hr=cox_c['hr'], fixed_cmpm_p_int=p_cox_cln)
            rows.append(rec)
            level_records.append(rec)
        if len(miss_df) > 0:
            ic4_m = _ols_stratum(miss_df[miss_df.delta_ic4_z.notna()])
            cox_m = _cox_stratum(miss_df)
            miss_rec = dict(modifier=cln_col, caption=caption, code='missing', level='Missing', is_missing=1,
                            known_n_ic4=ic4_m['n'], ic4_beta=ic4_m['beta'], ic4_low=ic4_m['low'],
                            ic4_high=ic4_m['high'], ic4_p=ic4_m['p_value'], ic4_p_int=None,
                            known_n_cmpm=cox_m['n'], cmpm_events=cox_m['events'], cmpm_min_events=cox_m['min_events'],
                            cmpm_hr=cox_m['hr'], cmpm_low=cox_m['low'], cmpm_high=cox_m['high'],
                            cmpm_p=cox_m['p_value'], cmpm_p_int=None,
                            fixed_n_ic4=0, fixed_ic4_beta=None, fixed_ic4_p_int=None,
                            fixed_n_cmpm=0, fixed_cmpm_events=0, fixed_cmpm_hr=None, fixed_cmpm_p_int=None)
            rows.append(miss_rec)
            level_records.append(miss_rec)
        summary.append(dict(modifier=cln_col, caption=caption, known_ic4_n=int(known_df.delta_ic4_z.notna().sum()),
                            missing_ic4_n=int(miss_df.delta_ic4_z.notna().sum()),
                            known_cmpm_n=int(known_df.cmpm_broad_bin_ge0_event.notna().sum()),
                            missing_cmpm_n=int(miss_df.cmpm_broad_bin_ge0_event.notna().sum()),
                            known_cmpm_events=int(known_df.cmpm_broad_bin_ge0_event.sum()),
                            missing_cmpm_events=int(miss_df.cmpm_broad_bin_ge0_event.sum()),
                            ic4_p_int=p_ic4_known, cmpm_p_int=p_cox_known,
                            fixed_ic4_p_int=p_ic4_cln, fixed_cmpm_p_int=p_cox_cln,
                            levels=level_records))
    return dict(groups=summary, rows=rows)


def analyse(x, b):
    """Run all primary-design supplements locally from the locked matches."""
    assert len(x) == 93077 and b.person_uid.nunique() == len(b) == 22252
    components = network(x[x.rel_wave.eq(0)])
    source = read_source()
    end, first = observation(x, source)
    assert not end.intact.any()
    residual, decomposition = residuals(x, source)
    return dict(excess=excess(x), strata=strata(x, b), residual=residual,
                decomposition=decomposition, complete=complete_pairs(x, components),
                exits=exit_counts(end), adl=adl_persistence(x, first, components),
                subgroups=observed_subgroups(x, b),
                methods={
                    'excess': 'Two-sided 95% delta intervals for exposed first observed intervals, fixed standardization sample. Full matched-pair CR1 logit sandwich includes country intercepts and all estimable nuisance parameters.',
                    'strata': 'Broad lagged Model 3 within known index states. Any positive diagnosis establishes disease. All four negative results establish absence. Report incomplete negatives separately. Event composition cannot apportion exposure attribution.',
                    'residual': 'Same visits as the original composite. Scale the point sum excluding mood by the original or own SD among first eligible observations in each cohort. Refit all piecewise terms with country effects and matched-pair clustering. Verify residual plus mood contribution equals the original coefficient. An availability check fits all scorable residuals.',
                    'complete': 'Complete observed pairs at -1, 0 and a common elapsed year in [6,7]. Mean exposed minus control change since -1, CR1 normal interval clustered by connected component of the entire matched network.',
                    'exits': 'Check both original partners at the next fielded country interview after their last linked visit. Prioritize end of fieldwork, spouse death or widowhood, respondent death, separation or change, ELSA status 9 after wave 6, then loss or unresolved linkage. Death status codes 5 or 6, widowhood 7. Both deaths in one interval contribute to the spouse category.',
                    'adl': 'All exposed index ADL cases. Unobserved includes linked visits with a missing ADL count. Persistent minus resolved difference in change from -1 to +2, same baseline adjustment and country effects as the piecewise model, connected-cluster CR1. Requires intact linked partnerships at both +1 and +2, observed ADL at +1 and observed outcomes. Post-exposure survival and observation select this comparison.',
                    'subgroups': 'Separate known modifier levels from missing records using OLS with t-intervals and LRT interaction for delta_ic4_z and Efron Cox with LRT interaction for broad CMPM.'
                })
