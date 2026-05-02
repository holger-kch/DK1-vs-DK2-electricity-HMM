"""
fit_hmm_comparison.py
---------------------
Fits the Janczura & Weron (2010) two-regime HMM to DK1 and DK2 electricity
price data and saves the results to hmm_comparison_results.pkl.

Run once:
    python fit_hmm_comparison.py

The notebook DK1_vs_DK2_comparison.ipynb then loads the saved results
instead of re-fitting every time.
"""

import numpy as np
import pandas as pd
import pickle
import os
import warnings
from statsmodels.tsa.seasonal import STL
from scipy.optimize import minimize

warnings.filterwarnings('ignore')

# =============================================================================
# Data loading & preparation
# =============================================================================

EPS_PRICE = 1.0


def load_and_prepare(filename, area_name):
    """Load hourly data, aggregate to daily, cut at 2020, deseasonalize with STL."""
    df_hourly = pd.read_csv(filename, sep=';', decimal=',')
    df_hourly['HourDK'] = pd.to_datetime(df_hourly['HourDK'])
    df_hourly = df_hourly.sort_values('HourDK').reset_index(drop=True)

    df_hourly['Date'] = df_hourly['HourDK'].dt.date
    df = df_hourly.groupby('Date').agg(Price=('SpotPriceEUR', 'mean')).reset_index()
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date').reset_index(drop=True)

    df = df[df['Date'] <= '2020-12-31'].reset_index(drop=True)

    n_before = len(df)
    df = df.dropna(subset=['Price']).reset_index(drop=True)
    n_dropped = n_before - len(df)
    if n_dropped > 0:
        print(f'  {area_name}: dropped {n_dropped} rows with NaN prices')

    print(f'{area_name}: {len(df)} daily obs, '
          f'{df["Date"].min().date()} to {df["Date"].max().date()}')
    print(f'  Price: mean={df["Price"].mean():.2f}, std={df["Price"].std():.2f}, '
          f'min={df["Price"].min():.2f}, max={df["Price"].max():.2f}')

    # Step 1: Day-of-week median
    df['dow'] = df['Date'].dt.dayofweek
    dow_median = df.groupby('dow')['Price'].median()
    df['Price_dow_adj'] = df['Price'] - df['dow'].map(dow_median)

    # Step 2: STL for annual seasonality
    ts = df.set_index('Date')['Price_dow_adj']
    full_idx = pd.date_range(ts.index.min(), ts.index.max(), freq='D')
    ts = ts.reindex(full_idx).interpolate(method='linear')
    stl_result = STL(ts, period=365, robust=True).fit()
    annual_stl = stl_result.seasonal.reindex(df['Date']).values

    deseasoned = df['Price_dow_adj'].values - annual_stl
    shift_centre = df['Price'].mean() - np.nanmean(deseasoned)
    df['Price_deseason'] = deseasoned + shift_centre

    shift = 0.0
    if df['Price_deseason'].min() <= 0:
        shift = abs(df['Price_deseason'].min()) + 1.0
    X_t = df['Price_deseason'].values + shift
    df['X_t'] = X_t

    print(f'  Deseasonalized (STL) X_t: mean={X_t.mean():.2f}, '
          f'std={X_t.std():.2f}, shift={shift:.2f}')
    print(f'  NaN count in X_t: {np.isnan(X_t).sum()}')
    print(f'  T = {len(X_t)}')

    return df, X_t, shift


# =============================================================================
# Numerics helpers
# =============================================================================

def logsumexp(a, b=None):
    a = np.asarray(a)
    a_max = a.max()
    if a_max == -np.inf:
        return -np.inf
    if b is None:
        return a_max + np.log(np.sum(np.exp(a - a_max)))
    else:
        return a_max + np.log(np.sum(np.asarray(b) * np.exp(a - a_max)))


LOG_ZERO = -1e10


# =============================================================================
# Emission densities
# =============================================================================

def log_emission_base(X, params):
    T = len(X)
    alpha1 = params['alpha1']
    beta = params['beta']
    sigma1 = params['sigma1']
    gamma_exp = params['gamma_exp']

    if 0 < beta < 2:
        x_prev_0 = alpha1 / beta
    else:
        x_prev_0 = X[0]

    x_prev = np.empty(T)
    x_prev[0] = x_prev_0
    x_prev[1:] = X[:-1]

    mu = x_prev + alpha1 - beta * x_prev
    s = sigma1 * np.maximum(x_prev, EPS_PRICE) ** gamma_exp
    s = np.maximum(s, 1e-10)

    return -0.5 * np.log(2 * np.pi) - np.log(s) - 0.5 * ((X - mu) / s) ** 2


def log_emission_spike(X, params):
    T = len(X)
    m = params['m']
    alpha2 = params['alpha2']
    sigma2 = params['sigma2']

    log_g = np.full(T, LOG_ZERO)
    above = X > m
    if above.any():
        y = X[above] - m
        log_y = np.log(y)
        log_g[above] = (-0.5 * np.log(2 * np.pi * sigma2**2)
                        - log_y
                        - 0.5 * ((log_y - alpha2) / sigma2)**2)
    return log_g


def log_emission(X, params):
    log_g = np.zeros((len(X), 2))
    log_g[:, 0] = log_emission_base(X, params)
    log_g[:, 1] = log_emission_spike(X, params)
    return log_g


# =============================================================================
# Forward-Backward
# =============================================================================

def forward(X, params):
    T = len(X)
    log_pi = np.log(params['pi'])
    log_P = np.log(params['P'])
    log_g = log_emission(X, params)
    log_alpha = np.zeros((T, 2))
    log_alpha[0] = log_pi + log_g[0]
    for t in range(1, T):
        for j in range(2):
            log_alpha[t, j] = logsumexp(log_alpha[t-1] + log_P[:, j]) + log_g[t, j]
    return log_alpha


def backward(X, params):
    T = len(X)
    log_P = np.log(params['P'])
    log_g = log_emission(X, params)
    log_beta = np.zeros((T, 2))
    for t in range(T - 2, -1, -1):
        for i in range(2):
            log_beta[t, i] = logsumexp(log_P[i, :] + log_g[t+1, :] + log_beta[t+1, :])
    return log_beta


def e_step(X, params):
    T = len(X)
    log_P = np.log(params['P'])
    log_g = log_emission(X, params)
    log_alpha = forward(X, params)
    log_beta = backward(X, params)
    log_likelihood = logsumexp(log_alpha[T-1])

    log_gamma = log_alpha + log_beta
    log_gamma_norm = np.array([logsumexp(log_gamma[t]) for t in range(T)])
    gamma = np.exp(log_gamma - log_gamma_norm[:, None])

    xi = np.zeros((T - 1, 2, 2))
    for t in range(T - 1):
        log_xi_t = np.zeros((2, 2))
        for i in range(2):
            for j in range(2):
                log_xi_t[i, j] = (log_alpha[t, i] + log_P[i, j]
                                  + log_g[t+1, j] + log_beta[t+1, j])
        log_xi_norm = logsumexp(log_xi_t.ravel())
        xi[t] = np.exp(log_xi_t - log_xi_norm)

    return gamma, xi, log_likelihood


# =============================================================================
# M-Step
# =============================================================================

def m_step(X, gamma, xi, params_old):
    m = params_old['m']

    pi_new = gamma[0] / gamma[0].sum()

    P_new = np.zeros((2, 2))
    for i in range(2):
        for j in range(2):
            P_new[i, j] = xi[:, i, j].sum()
        row_sum = P_new[i].sum()
        if row_sum > 0:
            P_new[i] /= row_sum

    w_base = gamma[1:, 0]
    X_curr = X[1:]
    X_prev = X[:-1]

    def neg_weighted_loglik_base(theta):
        a1, b, s1, g = theta
        if s1 <= 0:
            return 1e20
        mu = X_prev + a1 - b * X_prev
        s = s1 * np.maximum(X_prev, EPS_PRICE) ** g
        s = np.maximum(s, 1e-10)
        ll = -0.5 * np.log(2 * np.pi) - np.log(s) - 0.5 * ((X_curr - mu) / s) ** 2
        return -np.sum(w_base * ll)

    x0_base = [params_old['alpha1'], params_old['beta'],
               params_old['sigma1'], params_old['gamma_exp']]
    bounds_base = [(None, None), (1e-6, None), (1e-6, None), (0.0, 2.0)]
    res = minimize(neg_weighted_loglik_base, x0_base, method='L-BFGS-B',
                   bounds=bounds_base, options={'maxiter': 200, 'ftol': 1e-10})
    alpha1_new, beta_new, sigma1_new, gamma_exp_new = res.x

    w_spike = gamma[:, 1]
    above_m = X > m
    if above_m.sum() > 0:
        y = np.log(X[above_m] - m)
        w_s = w_spike[above_m]
        w_s_sum = w_s.sum()
        if w_s_sum > 1e-10:
            alpha2_new = np.sum(w_s * y) / w_s_sum
            sigma2_sq = np.sum(w_s * (y - alpha2_new)**2) / w_s_sum
            sigma2_new = np.sqrt(max(sigma2_sq, 1e-10))
        else:
            alpha2_new, sigma2_new = params_old['alpha2'], params_old['sigma2']
    else:
        alpha2_new, sigma2_new = params_old['alpha2'], params_old['sigma2']

    return {
        'pi': pi_new, 'P': P_new,
        'alpha1': alpha1_new, 'beta': beta_new,
        'sigma1': sigma1_new, 'gamma_exp': gamma_exp_new,
        'alpha2': alpha2_new, 'sigma2': sigma2_new,
        'm': m,
    }


# =============================================================================
# EM fit with restarts
# =============================================================================

def fit_hmm(X, max_iter=200, tol=1e-6, verbose=True, m=None,
            spike_quantile=0.90, seed=None):
    T = len(X)
    rng = np.random.RandomState(seed)

    if m is None:
        m = np.percentile(X, spike_quantile * 100)

    dX = X[1:] - X[:-1]
    X_prev = X[:-1]
    Z = np.column_stack([np.ones(T-1), -X_prev])
    beta_ols = np.linalg.lstsq(Z, dX, rcond=None)[0]
    alpha1_init = beta_ols[0]
    beta_init = max(beta_ols[1], 0.001)
    resid = dX - alpha1_init + beta_init * X_prev
    sigma1_init = max(resid.std(), 1.0)
    gamma_exp_init = 0.0

    above_m = X > m
    if above_m.sum() > 5:
        y_init = np.log(X[above_m] - m)
        alpha2_init = y_init.mean()
        sigma2_init = max(y_init.std(), 0.1)
    else:
        alpha2_init, sigma2_init = 2.0, 1.0

    if seed is not None:
        alpha1_init *= (1 + 0.3 * rng.randn())
        beta_init = max(beta_init * (1 + 0.2 * rng.randn()), 0.001)
        sigma1_init = max(sigma1_init * (1 + 0.3 * rng.randn()), 1.0)
        alpha2_init += 0.5 * rng.randn()
        sigma2_init = max(sigma2_init * (1 + 0.3 * rng.randn()), 0.1)
        p11 = np.clip(0.95 + 0.04 * rng.randn(), 0.8, 0.999)
        p22 = np.clip(0.50 + 0.25 * rng.randn(), 0.1, 0.95)
    else:
        p11, p22 = 0.95, 0.50

    params = {
        'pi': np.array([0.9, 0.1]),
        'P': np.array([[p11, 1 - p11], [1 - p22, p22]]),
        'alpha1': alpha1_init, 'beta': beta_init,
        'sigma1': sigma1_init, 'gamma_exp': gamma_exp_init,
        'alpha2': alpha2_init, 'sigma2': sigma2_init,
        'm': m,
    }

    log_likelihoods = []
    for it in range(max_iter):
        gamma, xi, ll = e_step(X, params)
        log_likelihoods.append(ll)
        if verbose and (it % 20 == 0 or it < 3):
            print(f'  Iter {it:3d}: log L = {ll:.2f}')
        if it > 0 and abs(ll - log_likelihoods[-2]) < tol:
            if verbose:
                print(f'  Converged at iteration {it}')
            break
        params = m_step(X, gamma, xi, params)

    gamma, xi, ll = e_step(X, params)
    log_likelihoods.append(ll)
    return params, gamma, log_likelihoods


def fit_hmm_restarts(X, n_restarts=5, max_iter=200, tol=1e-6, verbose=True):
    best_ll = -np.inf
    best_params, best_gamma, best_history = None, None, None

    for r in range(n_restarts):
        seed = None if r == 0 else r * 42
        if verbose:
            print(f'\n--- Restart {r+1}/{n_restarts} (seed={seed}) ---')
        params_r, gamma_r, ll_r = fit_hmm(X, max_iter=max_iter, tol=tol,
                                           verbose=verbose, seed=seed)
        final_ll = ll_r[-1]
        if final_ll > best_ll:
            best_ll = final_ll
            best_params = params_r
            best_gamma = gamma_r
            best_history = ll_r
            if verbose:
                print(f'  *** New best: log L = {final_ll:.2f}')

    if verbose:
        print(f'\nBest log L = {best_ll:.2f}')
    return best_params, best_gamma, best_history


# =============================================================================
# Main
# =============================================================================

if __name__ == '__main__':
    import time

    OUTPUT_FILE = 'hmm_comparison_results.pkl'

    print('=' * 60)
    print('Loading and preparing data')
    print('=' * 60)
    df_dk1, X_dk1, shift_dk1 = load_and_prepare('Elspotprices_DK1.csv', 'DK1')
    print()
    df_dk2, X_dk2, shift_dk2 = load_and_prepare('Elspotprices_DK2.csv', 'DK2')

    print('\n' + '=' * 60)
    print('Fitting HMM to DK1')
    print('=' * 60)
    t0 = time.time()
    params_dk1, gamma_dk1, ll_hist_dk1 = fit_hmm_restarts(X_dk1, n_restarts=5)
    print(f'DK1 fitting done in {time.time() - t0:.1f}s')

    print('\n' + '=' * 60)
    print('Fitting HMM to DK2')
    print('=' * 60)
    t0 = time.time()
    params_dk2, gamma_dk2, ll_hist_dk2 = fit_hmm_restarts(X_dk2, n_restarts=5)
    print(f'DK2 fitting done in {time.time() - t0:.1f}s')

    results = {
        'params_dk1': params_dk1,
        'params_dk2': params_dk2,
        'gamma_dk1': gamma_dk1,
        'gamma_dk2': gamma_dk2,
        'll_hist_dk1': ll_hist_dk1,
        'll_hist_dk2': ll_hist_dk2,
        'X_dk1': X_dk1,
        'X_dk2': X_dk2,
        'shift_dk1': shift_dk1,
        'shift_dk2': shift_dk2,
    }

    with open(OUTPUT_FILE, 'wb') as f:
        pickle.dump(results, f)

    print(f'\nResults saved to {OUTPUT_FILE}')
    print('You can now run DK1_vs_DK2_comparison.ipynb without re-fitting.')
