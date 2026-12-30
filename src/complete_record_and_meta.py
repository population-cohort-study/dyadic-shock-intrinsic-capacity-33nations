"""Complete-record regression, random-effects meta-analysis and secondary models.

All inputs are read directly from the locally harmonized panels in data_clean/
and primary summary tables in results/. No external or individual-record exports
are written.
"""
from pathlib import Path
import json, os, sys
sys.dont_write_bytecode = True
for _name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'

import numpy as np
import pandas as pd
from scipy import linalg, optimize, stats
import trajectory
import survival

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / 'results'
DATA = ROOT / 'data_clean'
Z = stats.norm.ppf(.975)
END = 'cmpm_broad_bin_ge0'
COV = ['age_tm1', 'female', 'educ_cat_cln', 'wealth_tertile_tm1_cln', 'rural_tm1_cln',
       'chronic_count_tm1_cln', 'ic4_z_tm1', 'soc_active_tm1_cln', 'vig_active_tm1_cln']
TASKS = ['primary_cox_cmpm_broad', 'sec_cox_cmpm_lagged_gt0', 'sec_cox_cmpm_strict', 'sec_cox_cmm3']
ENDPOINTS_MAP = {
    'primary_cox_cmpm_broad': 'cmpm_broad_bin_ge0',
    'sec_cox_cmpm_lagged_gt0': 'cmpm_broad_bin_gt0',
    'sec_cox_cmpm_strict': 'cmpm_strict_bin_ge0',
    'sec_cox_cmm3': 'cmm3_bin_ge0',
}


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False,
                      default=lambda v: v.item(), separators=(',', ':'))


def prepare_complete_record_frames():
    """Apply documented fixed-level baseline covariate coding for complete-record models."""
    local = pd.read_csv(DATA / 'dyadic_matched_baseline_t0_survival_33countries.csv')
    panel = pd.read_csv(DATA / 'dyadic_matched_piecewise_panel_33countries.csv', low_memory=False)
    z0 = panel[panel.rel_wave.eq(0)].set_index('person_uid').loc[local.person_uid]
    b = local.copy()
    b['delta_ic4_z'] = z0['ic4_z'].to_numpy() - b['ic4_z_tm1'].to_numpy()
    b['delta_psych_z'] = z0['psych_cont_z'].to_numpy() - b['psych_cont_z_tm1'].to_numpy()
    b['age_65plus'] = (b['age_tm1'] >= 65).astype(int)
    b['educ_cat_cln'] = b['educ_cat'].fillna(1).astype(int)
    b['wealth_tertile_tm1_cln'] = b['wealth_tertile_tm1'].fillna(2).astype(int)
    b['rural_tm1_cln'] = b['rural_tm1'].fillna(0).astype(int)
    b['soc_active_tm1_cln'] = b['soc_active_tm1'].fillna(0).astype(int)
    b['vig_active_tm1_cln'] = b['vig_active_tm1'].fillna(0).astype(int)
    b['vig_active_t0_cln'] = z0['vig_active'].fillna(0).astype(int).to_numpy()
    b['chronic_count_tm1_cln'] = b['chronic_count_tm1'].fillna(1.)
    b['sp_age_tm1_cln'] = b['sp_age_tm1'].fillna(b['age_tm1'])
    b['region_macro'] = b['region'].where(~b['country_iso'].eq('MEX'), 'Latin America')

    p = panel.copy()
    p['educ_cat_cln'] = p['educ_cat'].fillna(1).astype(int)
    p['wealth_tertile_tm1_cln'] = p['wealth_tertile_tm1'].fillna(2).astype(int)
    p['rural_tm1_cln'] = p['rural_tm1'].fillna(0).astype(int)
    p['soc_active_tm1_cln'] = p['soc_active_tm1'].fillna(0).astype(int)
    p['vig_active_tm1_cln'] = p['vig_active_tm1'].fillna(0).astype(int)
    p['chronic_count_tm1_cln'] = p['chronic_count_tm1'].fillna(1.)
    p['sp_age_tm1_cln'] = p['sp_age_tm1'].fillna(p['age_tm1'])
    p['age_sq_tm1_c'] = ((p['age_tm1'] - 65.) / 10.) ** 2
    return b, p


def _fmt_p(p):
    return '<0.001' if p < 0.001 else f'{p:.3f}'


def km(group, stem):
    t = group[stem + '_years'].round(6).to_numpy()
    events = group[stem + '_event'].to_numpy()
    assert np.isin(events, [0, 1]).all() and min(t) > 0
    s = 1.
    green = 0.
    result = [dict(t=0., inc=0., low=0., high=0.)]
    for tt in np.unique(t):
        at = (t >= tt).sum()
        failures = events[t == tt].sum()
        s *= 1 - failures / at
        if 0 < s < 1:
            green += failures / (at * (at - failures))
            eta = np.log(-np.log(s))
            margin = Z * np.sqrt(green) / abs(np.log(s))
            lo, hi = -np.expm1(-np.exp([eta - margin, eta + margin]))
        else:
            lo = hi = 1 - s
        result.append(dict(t=float(tt), inc=float(100 * (1 - s)), low=float(100 * lo), high=float(100 * hi)))
    return dict(n=len(t), events=int(events.sum()), points=result,
                risk=[int((t >= v).sum()) for v in (0, 2, 4, 6, 8)])


def model3(d, omit=None):
    vars_ = [k for k in COV if k != omit]
    x = pd.get_dummies(d[vars_], columns=[k for k in ['educ_cat_cln', 'wealth_tertile_tm1_cln'] if k in vars_],
                       dtype=float, drop_first=True).to_numpy(float)
    assert np.isfinite(x).all()
    return (x - x.mean(0)) / np.maximum(x.std(0), 1.e-8)


def cox_pair_clustered(d, name):
    d = d.dropna(subset=[END + '_event', END + '_years', *COV]).sort_values(
        ['country_iso', END + '_years'], ascending=[True, False])
    t = d[END + '_years'].to_numpy()
    y = d[END + '_event'].to_numpy()
    f = survival.Followup(np.arange(len(d)), t, t, t, y)
    x = np.column_stack([d.exposed_shock, model3(d)])
    fit = survival.Cox(f, pd.factorize(d.country_iso)[0])
    b, cov, _, status, it = survival._fit(fit, x, d.pair_id.to_numpy(), 1)
    se = float(np.sqrt(cov[0, 0]))
    assert status == 'ok'
    return dict(subtype=name, n=len(y), pairs=d.pair_id.nunique(), events=int(y.sum()),
                beta=float(b[0]), se=se, hr=float(np.exp(b[0])), low=float(np.exp(b[0] - Z * se)),
                high=float(np.exp(b[0] + Z * se)), p_value=float(2 * stats.norm.sf(abs(b[0] / se))),
                iterations=it)


def _breslow_model_based(d, stem, cov_names):
    """Country-stratified Breslow Cox with observed-information SE matching survival::coxph."""
    sub = d.dropna(subset=[stem + '_event', stem + '_years', *cov_names]).sort_values(
        ['country_iso', stem + '_years'], ascending=[True, False])
    t = sub[stem + '_years'].to_numpy(float)
    y = sub[stem + '_event'].to_numpy(float)
    cat_cols = [c for c in ('educ_cat_cln', 'wealth_tertile_tm1_cln') if c in cov_names]
    design_df = pd.get_dummies(sub[cov_names], columns=cat_cols, dtype=float, drop_first=True)
    raw_x = np.column_stack([sub.exposed_shock.to_numpy(float), design_df.to_numpy(float)])
    sd = np.where(raw_x.std(0) > 0, raw_x.std(0), 1.)
    mu = raw_x.mean(0)
    mu[0], sd[0] = 0., 1.
    xs = (raw_x - mu) / sd
    f = survival.Followup(np.arange(len(sub)), t, t, t, y)
    engine = survival.Cox(f, pd.factorize(sub.country_iso)[0])
    b = np.zeros(xs.shape[1])
    a = engine.intercepts
    for _ in range(40):
        ll, score, info, _ = engine.state(xs, b, a)
        step = np.linalg.solve(info, score)
        b += step
        if np.max(np.abs(score)) < 1e-9:
            break
    _, _, info, _ = engine.state(xs, b, a)
    se = float(np.sqrt(np.linalg.inv(info)[0, 0]))
    b0 = float(b[0])
    hr = float(np.exp(b0))
    lo = float(np.exp(b0 - Z * se))
    hi = float(np.exp(b0 + Z * se))
    pval = float(2 * stats.norm.sf(abs(b0 / se)))
    return dict(n=len(sub), events=int(y.sum()), hr=hr, low=lo, high=hi, p_value=pval)


def fit_complete_record_cox(b):
    m1 = ['age_tm1', 'female']
    m2 = [*m1, 'educ_cat_cln', 'wealth_tertile_tm1_cln', 'rural_tm1_cln']
    m3 = COV
    out = {}
    for task_key, stem in ENDPOINTS_MAP.items():
        fits = [_breslow_model_based(b, stem, cols) for cols in (m1, m2, m3)]
        f3 = fits[2]
        rr_conv = (1 - 0.5 ** np.sqrt(f3['hr'])) / (1 - 0.5 ** (1 / np.sqrt(f3['hr'])))
        lo_conv = (1 - 0.5 ** np.sqrt(f3['low'])) / (1 - 0.5 ** (1 / np.sqrt(f3['low'])))
        ev_pt = float(rr_conv + np.sqrt(max(0., rr_conv * (rr_conv - 1)))) if rr_conv >= 1 else 1.
        ev_ci = float(lo_conv + np.sqrt(max(0., lo_conv * (lo_conv - 1)))) if lo_conv >= 1 else 1.
        table = [
            {'Variable': 'exposed_shock', 'Level': '0',
             **{f'Model {i} HR (95% CI)': 'Reference' for i in (1, 2, 3)},
             **{f'Model {i} P-value': '' for i in (1, 2, 3)}},
            {'Variable': 'exposed_shock', 'Level': '1',
             **{f'Model {i} HR (95% CI)': f"{f['hr']:.3f} ({f['low']:.3f}-{f['high']:.3f})"
                for i, f in enumerate(fits, 1)},
             **{f'Model {i} P-value': _fmt_p(f['p_value']) for i, f in enumerate(fits, 1)}},
        ]
        summary = [{'Model': f'Model {i}', 'N': f['n'], 'Events': f['events']}
                   for i, f in enumerate(fits, 1)]
        e_val = [{'Effect': f3['hr'], 'CI_lower': f3['low'],
                  'CI_upper': f3['high'], 'E_value_estimate': ev_pt,
                  'E_value_CI': ev_ci, 'P_value_exact': f3['p_value']}]
        km_sum = [
            {'Group': '0', 'N': int(b.loc[b.exposed_shock.eq(0), stem + '_event'].count()),
             'Events': int(b.loc[b.exposed_shock.eq(0), stem + '_event'].sum())},
            {'Group': '1', 'N': int(b.loc[b.exposed_shock.eq(1), stem + '_event'].count()),
             'Events': int(b.loc[b.exposed_shock.eq(1), stem + '_event'].sum())},
        ]
        out[task_key] = dict(table=table, model_summary=summary, e_value=e_val, km_summary=km_sum)
    return out


def _dl_hk(est, se, log_scale=False):
    est = np.asarray(est, float)
    se = np.asarray(se, float)
    k = len(est)
    df = k - 1
    w = 1. / (se ** 2)
    fe = float((w @ est) / w.sum())
    q = float(w @ ((est - fe) ** 2))
    tau2 = max(0., (q - df) / (w.sum() - (w @ w) / w.sum()))
    wr = 1. / (se ** 2 + tau2)
    pooled = float((wr @ est) / wr.sum())
    se_dl = float(np.sqrt(1. / wr.sum()))
    q_re = float(wr @ ((est - pooled) ** 2))
    se_hk = se_dl * max(1., float(np.sqrt(q_re / df)))
    tcrit = float(stats.t.ppf(.975, df))
    lo, hi = pooled - tcrit * se_hk, pooled + tcrit * se_hk
    pval = float(2 * stats.t.sf(abs(pooled / se_hk), df))
    i2 = max(0., 100. * (q - df) / q) if q > 0 else 0.
    qp = float(stats.chi2.sf(q, df))
    weights = 100. * wr / wr.sum()
    if log_scale:
        val, clo, chi = float(np.exp(pooled)), float(np.exp(lo)), float(np.exp(hi))
    else:
        val, clo, chi = pooled, lo, hi
    return dict(estimate=val, low=clo, high=chi, p_value=pval, q=q, q_df=df,
                q_p=qp, tau2=tau2, i2=i2, weights=weights)


def _efron_cohort_cox(df):
    d = df.dropna(subset=['cmpm_broad_bin_ge0_event', 'cmpm_broad_bin_ge0_years']).copy()
    t = d['cmpm_broad_bin_ge0_years'].to_numpy(float)
    ev = d['cmpm_broad_bin_ge0_event'].to_numpy(int)
    cat_df = pd.get_dummies(
        d[['exposed_shock', 'age_tm1', 'female', 'educ_cat_cln', 'wealth_tertile_tm1_cln',
           'chronic_count_tm1_cln', 'ic4_z_tm1']],
        columns=['educ_cat_cln', 'wealth_tertile_tm1_cln'], dtype=float, drop_first=True
    )
    X = cat_df.to_numpy(float)
    order = np.argsort(-t, kind='stable')
    t, ev, X = t[order], ev[order], X[order]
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

    res = optimize.minimize(lambda z: nll_grad(z)[0], np.zeros(Xs.shape[1]),
                            jac=lambda z: nll_grad(z)[1], method='BFGS', options={'gtol': 1e-11})
    eps = 1e-6
    H = np.zeros((Xs.shape[1], Xs.shape[1]))
    for j in range(Xs.shape[1]):
        step = np.zeros(Xs.shape[1])
        step[j] = eps
        H[:, j] = (nll_grad(res.x + step)[1] - nll_grad(res.x - step)[1]) / (2 * eps)
    cov = np.linalg.inv(H) / np.outer(sd, sd)
    beta = float((res.x / sd)[0])
    se = float(np.sqrt(cov[0, 0]))
    return dict(n=len(d), events=int(ev.sum()), beta=beta, se=se,
                hr=float(np.exp(beta)), low=float(np.exp(beta - Z * se)),
                high=float(np.exp(beta + Z * se)),
                p_value=float(2 * stats.norm.sf(abs(beta / se))))


def _region_ols(df):
    d = df.dropna(subset=['delta_ic4_z']).copy()
    y = d['delta_ic4_z'].to_numpy(float)
    cat_df = pd.get_dummies(
        d[['exposed_shock', 'age_tm1', 'female', 'educ_cat_cln',
           'wealth_tertile_tm1_cln', 'chronic_count_tm1_cln']],
        columns=['educ_cat_cln', 'wealth_tertile_tm1_cln'], dtype=float, drop_first=True
    )
    X = np.column_stack([np.ones(len(d)), cat_df.to_numpy(float)])
    keep = [0, 1] + [j for j in range(2, X.shape[1]) if X[:, j].std() > 0]
    X = X[:, keep]
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    dof = len(y) - X.shape[1]
    s2 = float((res @ res) / dof)
    se = float(np.sqrt(s2 * np.linalg.inv(X.T @ X)[1, 1]))
    tcrit = float(stats.t.ppf(.975, dof))
    b1 = float(beta[1])
    return dict(n=len(y), beta=b1, se=se, low=b1 - tcrit * se, high=b1 + tcrit * se,
                p_value=float(2 * stats.t.sf(abs(b1 / se), dof)))


def fit_meta_analyses(b):
    cohorts = ['CHARLS', 'SHARE', 'ELSA', 'KLOSA', 'MHAS', 'HRS']
    c_fits = [_efron_cohort_cox(b[b.cohort.eq(c)]) for c in cohorts]
    c_pool = _dl_hk([f['beta'] for f in c_fits], [f['se'] for f in c_fits], log_scale=True)
    c_est_rows = []
    c_loo_rows = []
    for i, (c, f) in enumerate(zip(cohorts, c_fits)):
        c_est_rows.append({
            'Cohort': c, 'N': f['n'], 'Events': f['events'],
            'HR': round(f['hr'], 4), 'CI_lower': round(f['low'], 4), 'CI_upper': round(f['high'], 4),
            'Effect (95% CI)': f"{f['hr']:.2f} ({f['low']:.2f}-{f['high']:.2f})",
            'P_value': _fmt_p(f['p_value']), 'Random_weight_percent': round(float(c_pool['weights'][i]), 1),
        })
        sub_b = [x['beta'] for j, x in enumerate(c_fits) if j != i]
        sub_s = [x['se'] for j, x in enumerate(c_fits) if j != i]
        loo = _dl_hk(sub_b, sub_s, log_scale=True)
        c_loo_rows.append({
            'Omitted_cohort': c, 'Cohorts': len(cohorts) - 1,
            'Estimate': round(loo['estimate'], 4), 'CI_lower': round(loo['low'], 4),
            'CI_upper': round(loo['high'], 4), 'I2_percent': round(loo['i2'], 1),
        })
    cohorts_cmpm = {
        'cohort_estimates': {'data': c_est_rows},
        'table': {'data': [{
            'Model': 'Random effects', 'Method': 'DL', 'Adjustment': 'Modified Hartung-Knapp',
            'Cohorts': len(cohorts), 'Estimate': round(c_pool['estimate'], 4),
            'CI_lower': round(c_pool['low'], 4), 'CI_upper': round(c_pool['high'], 4),
            'P_value': _fmt_p(c_pool['p_value']),
        }]},
        'heterogeneity': {'data': [{
            'Cohorts': len(cohorts), 'Q': round(c_pool['q'], 1), 'Q_df': c_pool['q_df'],
            'Q_P_value': _fmt_p(c_pool['q_p']), 'I2_percent': round(c_pool['i2'], 1),
            'Tau2': round(c_pool['tau2'], 4),
        }]},
        'leave_one_out': {'data': c_loo_rows},
    }

    regions = ['East Asia', 'Western Europe', 'Eastern Europe', 'Western Asia',
               'Northern Europe', 'Southern Europe', 'Latin America', 'North America']
    r_fits = [_region_ols(b[b.region_macro.eq(r)]) for r in regions]
    r_pool = _dl_hk([f['beta'] for f in r_fits], [f['se'] for f in r_fits], log_scale=False)
    r_est_rows = []
    r_loo_rows = []
    for i, (r, f) in enumerate(zip(regions, r_fits)):
        r_est_rows.append({
            'Cohort': r, 'N': f['n'], 'Events': None,
            'Beta': round(f['beta'], 4), 'CI_lower': round(f['low'], 4), 'CI_upper': round(f['high'], 4),
            'P_value': _fmt_p(f['p_value']), 'Random_weight_percent': round(float(r_pool['weights'][i]), 1),
        })
        sub_b = [x['beta'] for j, x in enumerate(r_fits) if j != i]
        sub_s = [x['se'] for j, x in enumerate(r_fits) if j != i]
        loo = _dl_hk(sub_b, sub_s, log_scale=False)
        r_loo_rows.append({
            'Omitted_cohort': r, 'Cohorts': len(regions) - 1,
            'Estimate': round(loo['estimate'], 4), 'CI_lower': round(loo['low'], 4),
            'CI_upper': round(loo['high'], 4), 'I2_percent': round(loo['i2'], 1),
        })
    regions_ic4 = {
        'cohort_estimates': {'data': r_est_rows},
        'table': {'data': [{
            'Model': 'Random effects', 'Method': 'DL', 'Adjustment': 'Modified Hartung-Knapp',
            'Cohorts': len(regions), 'Estimate': round(r_pool['estimate'], 4),
            'CI_lower': round(r_pool['low'], 4), 'CI_upper': round(r_pool['high'], 4),
            'P_value': _fmt_p(r_pool['p_value']),
        }]},
        'heterogeneity': {'data': [{
            'Cohorts': len(regions), 'Q': round(r_pool['q'], 1), 'Q_df': r_pool['q_df'],
            'Q_P_value': _fmt_p(r_pool['q_p']), 'I2_percent': round(r_pool['i2'], 1),
            'Tau2': round(r_pool['tau2'], 4),
        }]},
        'leave_one_out': {'data': r_loo_rows},
    }
    return {'cohorts_cmpm': cohorts_cmpm, 'regions_ic4': regions_ic4}


def fit_complete_record_ml(p):
    """Gaussian random-intercept ML on complete baseline-covariate records."""
    req = ['age_tm1', 'age_sq_tm1_c', 'female', 'sp_age_tm1_cln', 'educ_cat_cln',
           'wealth_tertile_tm1_cln', 'rural_tm1_cln', 'ic4_z_tm1', 'psych_cont_z_tm1',
           'phys_cont_z_tm1', 'chronic_count_tm1_cln', 'soc_active_tm1_cln', 'vig_active_tm1_cln']
    base_ok = p.dropna(subset=req).sort_values(['pair_id', 'person_uid', 'wave']).reset_index(drop=True)
    out = {}
    for outcome in ('ic4_z', 'ic5_z', 'psych_cont_z', 'phys_cont_z', 'vit_z', 'cog_z'):
        d = base_ok.dropna(subset=[outcome]).reset_index(drop=True)
        e = d['exposed_shock'].to_numpy(float)
        post = d['post_shock'].to_numpy(float)
        tpre = d['time_pre'].to_numpy(float)
        tpost = d['time_post'].to_numpy(float)
        cat_df = pd.get_dummies(d[['educ_cat_cln', 'wealth_tertile_tm1_cln', 'country_iso']],
                                columns=['educ_cat_cln', 'wealth_tertile_tm1_cln', 'country_iso'],
                                dtype=float, drop_first=True)
        cont = d[['age_tm1', 'age_sq_tm1_c', 'female', 'sp_age_tm1_cln', 'rural_tm1_cln',
                  'ic4_z_tm1', 'psych_cont_z_tm1', 'phys_cont_z_tm1', 'chronic_count_tm1_cln',
                  'soc_active_tm1_cln', 'vig_active_tm1_cln']].to_numpy(float)
        X = np.column_stack([np.ones(len(d)), e * post, e, post, tpre, tpost,
                             e * tpre, e * tpost, cont, cat_df.to_numpy(float)])
        y = d[outcome].to_numpy(float)
        fit = trajectory._fit(X, y, d['person_uid'].to_numpy(), d['pair_id'].to_numpy(),
                              mixed=True)['random_intercept_ml']
        beta, var, _, _ = fit
        rows = []
        for idx, term in [(1, 'exp_x_post: 1 vs 0'), (6, 'exp_x_time_pre'), (7, 'exp_x_time_post')]:
            b_val = float(beta[idx])
            se_val = float(np.sqrt(var[idx, idx]))
            p_val = float(2 * stats.norm.sf(abs(b_val / se_val)))
            rows.append({
                'term': term,
                'n_subjects': int(d['person_uid'].nunique()),
                'n_observations': int(len(d)),
                'estimate': b_val,
                'confidence_interval_lower': b_val - Z * se_val,
                'confidence_interval_upper': b_val + Z * se_val,
                'p_value': p_val,
            })
        key = outcome[:3] if outcome in ('ic4_z', 'ic5_z') else outcome
        out[key] = rows
        if outcome == 'ic4_z':
            b_ols, *_ = np.linalg.lstsq(X, y, rcond=None)
            res_ols = y - X @ b_ols
            dof_ols = len(y) - X.shape[1]
            s2_ols = float((res_ols @ res_ols) / dof_ols)
            se_ols = float(np.sqrt(s2_ols * np.linalg.inv(X.T @ X)[1, 1]))
            tcrit_ols = float(stats.t.ppf(.975, dof_ols))
            est_ols = float(b_ols[1])
            out['ic4_complete_record_ols'] = [{
                'term': 'exp_x_post: 1 vs 0',
                'n_observations': int(len(d)),
                'estimate': est_ols,
                'confidence_interval_lower': est_ols - tcrit_ols * se_ols,
                'confidence_interval_upper': est_ols + tcrit_ols * se_ols,
                'p_value': float(2 * stats.t.sf(abs(est_ols / se_ols), dof_ols)),
            }]
    return out


def compute_table4_attenuation():
    """Explicitly compute all 18 descriptive attenuation percentages and first-order delta CIs for Table 4."""
    t4 = pd.read_csv(RES / 'table4_resilience_buffers_and_subgroups.csv', low_memory=False)
    t4 = t4[t4.design.eq('A_never')].copy()
    rows = []
    for key, label in [('soc_active_tm1', 'Social, baseline'),
                       ('vig_active_tm1', 'Vigorous, baseline'),
                       ('vig_active_t0', 'Vigorous, index'),
                       ('wealth_tertile_tm1', 'Wealth')]:
        for y in ('psych_cont_z', 'ic5_z'):
            for term in (['acute'] if key == 'soc_active_tm1' else ['year4', 'year6']):
                q = t4[(t4.modifier == key) & (t4.outcome == y) & (t4.term == term)]
                ref = q[q.contrast == 'subgroup_effect'].iloc[0]
                a = float(ref.beta)
                var_a = float(ref.se) ** 2
                for r in q[q.contrast == 'interaction'].itertuples():
                    sub = q[(q.contrast == 'subgroup_effect') & (q.level == str(r.level))].iloc[0]
                    b = float(sub.beta)
                    var_b = float(sub.se) ** 2
                    var_d = float(r.se) ** 2
                    cov_ab = 0.5 * (var_a + var_b - var_d)
                    pct = float(-100. * r.beta / a) if a < 0 else None
                    # Ratio R = 100 * (1 - B/A); dR/dA = 100*B/A^2, dR/dB = -100/A
                    g_a, g_b = 100. * b / (a ** 2), -100. / a
                    var_pct = max(0., (g_a ** 2) * var_a + (g_b ** 2) * var_b + 2. * g_a * g_b * cov_ab)
                    se_pct = float(np.sqrt(var_pct))
                    name = label if label != 'Wealth' else ('Middle wealth' if str(r.level) == '2' else 'High wealth')
                    rows.append({
                        'modifier': name, 'outcome': 'Mood' if y == 'psych_cont_z' else 'IC5',
                        'term': term, 'n_people': int(r.n_people),
                        'interaction_beta': float(r.beta), 'interaction_ci_low': float(r.ci_low),
                        'interaction_ci_high': float(r.ci_high), 'interaction_p': float(r.p_value),
                        'reference_beta': a, 'modified_beta': b,
                        'descriptive_attenuation_pct': pct,
                        'delta_ci_low_pct': pct - Z * se_pct if pct is not None else None,
                        'delta_ci_high_pct': pct + Z * se_pct if pct is not None else None,
                    })
    return rows


def additive(d, var):
    d = d[d[END + '_event'].notna() & d.cmpm_broad_bin_t0.notna()].copy()
    e = d.exposed_shock.to_numpy(float)
    m = (d[var] == (1 if var == 'wealth_tertile_tm1_cln' else 0)).to_numpy(float)
    y = d.cmpm_broad_bin_t0.to_numpy()
    country = pd.get_dummies(d.country_iso, dtype=float, drop_first=True)
    x = np.column_stack([np.ones(len(d)), e, m, e * m, model3(d, var), np.log(d.year_t0 - d.year_tm1), country])
    _, r, ix = linalg.qr(x[:, 4:], mode='economic', pivoting=True)
    rank = np.linalg.matrix_rank(r)
    x = np.column_stack([x[:, :4], x[:, 4 + ix[:rank]]])
    b = np.zeros(x.shape[1])
    b[0] = np.log(y.mean())
    for _ in range(50):
        mu = np.exp(x @ b)
        info = x.T @ (x * mu[:, None])
        u = x.T @ (y - mu)
        if max(abs(u)) < 1e-7:
            break
        b += np.linalg.solve(info, u)
    else:
        raise ArithmeticError('Modified Poisson iteration failed')
    pair = pd.factorize(d.pair_id)[0]
    scores = x * (y - mu)[:, None]
    totals = np.column_stack([np.bincount(pair, weights=v) for v in scores.T])
    bread = np.linalg.inv(info)
    n = len(d)
    g = len(totals)
    cov = bread @ (totals.T @ totals) @ bread * g / (g - 1) * (n - 1) / (n - len(b))
    a, c, j = np.exp([b[1], b[2], sum(b[1:4])])
    grad = np.array([j - a, j - c, j])
    estimate = float(j - a - c + 1)
    se = float(np.sqrt(grad @ cov[1:4, 1:4] @ grad))
    return dict(modifier=var, n=n, events=int(y.sum()), pairs=g, estimate=estimate, se=se,
                low=estimate - Z * se, high=estimate + Z * se,
                p_value=float(2 * stats.norm.sf(abs(estimate / se))),
                rr10=float(a), rr01=float(c), rr11=float(j),
                max_predicted_risk=float(max(mu)), n_risk_over_one=int((mu > 1).sum()))


def care(d):
    d = d[d.exposed_shock.eq(1)]
    m = d.multi_domain_shock_t0
    adl = d.sp_adl_count_t0
    out = []
    for label, mask in [('Single', m.eq(0)), ('Multiple', m.eq(1)), ('ADL 0', adl.eq(0)),
                        ('ADL 1', adl.eq(1)), ('ADL 2+', adl.ge(2))]:
        z = d[mask & d.external_care_support_t0.notna()]
        n = len(z)
        v = int(z.external_care_support_t0.sum())
        p = v / n
        center = (p + Z ** 2 / (2 * n)) / (1 + Z ** 2 / n)
        radius = Z * np.sqrt(p * (1 - p) / n + Z ** 2 / (4 * n ** 2)) / (1 + Z ** 2 / n)
        changes = []
        for col, kind in [('delta_ic4_z', 'ic4_z'), ('delta_psych_z', 'psych_cont_z')]:
            for ext in (0, 1):
                y = z.loc[z.external_care_support_t0.eq(ext), col].dropna()
                me = float(y.mean())
                ci = float(stats.t.ppf(.975, len(y) - 1) * y.sem())
                changes.append(dict(outcome=kind, external=ext, n=len(y), mean=me, low=me - ci, high=me + ci))
        out.append(dict(group=label, n=n, total=int(mask.sum()), supported=v,
                        proportion=float(p), low=float(center - radius), high=float(center + radius),
                        change=changes))
    return out


def run_secondary_and_sensitivity():
    RES.mkdir(exist_ok=True)
    b, x = prepare_complete_record_frames()
    previous = trajectory.EVENTS
    try:
        trajectory.EVENTS = ('vit_z',)
        ev = trajectory._Panel(x, 'A_never').event_study()
    finally:
        trajectory.EVENTS = previous

    cr_cox = fit_complete_record_cox(b)
    meta = fit_meta_analyses(b)
    cr_ml = fit_complete_record_ml(x)
    km_data = {}
    for win in ('ge0', 'gt0'):
        stem = 'cmpm_broad_bin_' + win
        km_data[win] = [km(b[b.exposed_shock.eq(arm) & b[stem + '_event'].notna()], stem) for arm in (0, 1)]

    c = cox_pair_clustered(b, 'All')
    sub = []
    cases = b[b.exposed_shock == 1]
    for lbl, col, flag in [('ADL', 'shock_adl_t0', 1), ('Stroke', 'shock_stroke_vasc_t0', 1),
                           ('Cognitive', 'shock_dementia_cog_t0', 1), ('Single', 'multi_domain_shock_t0', 0),
                           ('Multiple', 'multi_domain_shock_t0', 1)]:
        selected = cases.loc[cases[col] == flag, 'pair_id']
        sub.append(cox_pair_clustered(b[b.pair_id.isin(selected)], lbl))

    est = pd.read_csv(RES / 'table2_piecewise_lmm_trajectories.csv')
    ic4 = est.query("design=='A_never' and outcome=='ic4_z' and term=='acute' and model=='random_intercept_ml'").iloc[0]

    def eval_fn(r):
        return float(r + np.sqrt(r * (r - 1)))

    evalues = []
    for i, name in enumerate(['CMPM', 'Lagged CMPM', 'IC4']):
        if i < 2:
            native = cr_cox[TASKS[i]]['e_value'][0]
            rr, lower = native['Effect'], native['CI_lower']
        else:
            rr, lower = [float(v) for v in np.exp(-.91 * np.array([ic4.beta, ic4.ci_high]))]
        evalues.append(dict(outcome=name, rr=rr, lower=lower, point=eval_fn(rr), limit=eval_fn(lower)))

    reri = [additive(b, k) for k in ('soc_active_tm1_cln', 'vig_active_tm1_cln', 'wealth_tertile_tm1_cln')]
    reri_obs = []
    for k, raw_col in [('soc_active_tm1_cln', 'soc_active_tm1'),
                       ('vig_active_tm1_cln', 'vig_active_tm1'),
                       ('wealth_tertile_tm1_cln', 'wealth_tertile_tm1')]:
        known = b[raw_col].notna().to_numpy()
        rec = additive(b[known].copy(), k)
        rec['missing_excluded'] = int((b['cmpm_broad_bin_ge0_event'].notna() & b['cmpm_broad_bin_t0'].notna() & (~known)).sum())
        reri_obs.append(rec)

    from dual_analysis import dual_analysis
    from sensitivity import analyse
    data = dict(
        km=km_data,
        complete_record_cox=cr_cox,
        complete_record_ml=cr_ml,
        meta=meta,
        vitality_event=ev,
        subtype_cox=sub,
        full_cox_reconciliation=c,
        reri=reri,
        reri_observed=reri_obs,
        table4_attenuation=compute_table4_attenuation(),
        evalues=evalues,
        care=care(b),
    )
    data.update(dual_analysis())
    b_sens = b.drop(columns=['educ_cat', 'wealth_tertile_tm1', 'soc_active_tm1',
                             'cmpm_broad_bin', 'dep_high_bin'], errors='ignore')
    data['sensitivity'] = analyse(x, b_sens)

    s = data['sensitivity']
    tables = {k: data[k] for k in ('spouse_balance', 'dual_trajectory', 'design_cox')}
    tables['dual_balance'] = data['dual']['balance']
    tables.update({k: s[k] for k in ('strata', 'exits', 'residual', 'complete')})
    tables['excess'] = [dict(endpoint=k, **r) for k, r in s['excess'].items()]
    tables['adl'] = s['adl']['changes']
    tables['subgroups'] = s['subgroups']['rows']
    tables['reri_observed'] = data['reri_observed']
    tables['table4_attenuation'] = data['table4_attenuation']
    tables['complete_record_ols_ic4'] = cr_ml['ic4_complete_record_ols']
    for k, rows in tables.items():
        frame = pd.DataFrame(rows)
        assert not {'person_uid', 'couple_id', 'pair_id', 'spouse_uid'}.intersection(frame.columns)
        frame.to_csv(RES / f'supplement_{k}.csv', index=False, encoding='utf-8-sig', lineterminator='\n')

    (RES / 'secondary_and_sensitivity_results.json').write_text(dump(data), encoding='utf-8')
    print('Secondary, complete-record, meta-analysis and sensitivity outputs saved.', flush=True)
    return data


if __name__ == '__main__':
    run_secondary_and_sensitivity()
