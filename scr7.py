##
import numpy as np
import pandas as pd

def simulate_px(Px, n_vols, freq, sample_size=100):
    # Historical returns
    returns = np.log(Px.astype(float)).diff().dropna()
    # Block sample returns to preserve AUC, tails and X-sectional statistics
    rnd_returns = [returns.iloc[x:x+sample_size] for x in np.random.randint(len(returns), size=1)][0]
    # Block sample annualized vols
    vol = rnd_returns.std()*np.sqrt(252) * n_vols
    # Simulate Geometric Brownian Motion
    rnd_norm = pd.DataFrame(np.random.normal(0, 1, size=(Px.shape[0], Px.shape[1])), Px.index, Px.columns)
    # Perform Cholesky decomposition on coefficient matrix
    rnd_corr = rnd_returns.corr().interpolate()
    R = np.linalg.cholesky(rnd_corr)
    epsilon = np.inner(rnd_norm, R)
    dt = 1 / freq
    noise = (r/100 - 0.5 * v**2) * dt + vol * np.sqrt(dt) * pd.DataFrame(epsilon, Px.index, Px.columns)
    noise = np.exp(noise.astype(float))
    # Generate prices with noise
    sim_px = Px.ewm(span=3).mean() * noise
    return sim_px, noise


import numpy as np
import pandas as pd
import warnings
import nolds
from joblib import Parallel, delayed

def compute_correlation_dimension(price_df, lookback=100, step_size=5, n_jobs=-1, min_valid_points=50):
    """
    Compute rolling correlation dimensions for one or multiple assets.
    Avoids look-ahead bias by handling NaNs within each window.
    """
    # --- Input checks ---
    if not isinstance(price_df, (pd.DataFrame, pd.Series)):
        raise TypeError("Input must be a pandas DataFrame or Series.")
    if lookback < min_valid_points:
        raise ValueError(f"Lookback ({lookback}) must be >= min_valid_points ({min_valid_points}).")

    # Ensure DataFrame format
    price_df = price_df.to_frame(name=getattr(price_df, "name", "Asset")) if isinstance(price_df, pd.Series) else price_df
    if price_df.isna().all().all():
        raise ValueError("Price DataFrame contains only NaNs.")

    dates, assets = price_df.index, price_df.columns
    window_idx = range(0, len(dates) - lookback + 1, step_size)
    window_dates = [dates[i + lookback - 1] for i in window_idx]

    def compute_window(prices, start):
        window = pd.Series(prices[start:start + lookback]).ffill()
        if window.isna().any():
            return np.nan
        logret = np.log(window / window.shift(1)).dropna()
        if len(logret) < min_valid_points:
            return np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            try:
                val = nolds.corr_dim(logret, emb_dim=3)
                return val if np.isfinite(val) else np.nan
            except Exception:
                return np.nan

    # Parallel per asset
    corr_dim_results = {
        asset: Parallel(n_jobs=n_jobs)(
            delayed(compute_window)(price_df[asset].values, i) for i in window_idx
        )
        for asset in assets
    }

    return pd.DataFrame(corr_dim_results, index=window_dates)


