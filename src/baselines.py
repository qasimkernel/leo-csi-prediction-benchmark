"""
Closed-form linear, phase-tracking, derotated-phase, and ring-projection baselines
for LEO CSI prediction.

Implements:
- 13 scalable (user-independent) baselines:
    Copy_Prev, Lin_Global, CF_Shared_LS, CF_LS_Kproj, CF_LS_Kproj_EstR,
    Proj_LoS, Slide_W8, Slide_W32, WinMean_K4_Base, Lin_Extrap_2Step,
    Phase_Extrap_K4, Phase_Extrap_K8, Derot_Phase_K
- 1 per-user baseline (Same-User split only):
    LS_PerUser_K
- Theoretical bounds (reference only, not methods):
    oracle_ar1_bound, steady_state_kalman_ar1_bound, regime_floor_bound
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from src.physics import (
    LOS_AMP,
    SIG2,
    TEST_END_TARGET,
    TRAIN_END_TARGET,
    VAL_END_TARGET,
    ChannelConfig,
    generate_channel,
    make_chronological_splits,
    permute_users_test,
)

SCALABLE_BASELINES: Tuple[str, ...] = (
    "Copy_Prev",
    "Lin_Global",
    "CF_Shared_LS",
    "CF_LS_Kproj",
    "CF_LS_Kproj_EstR",
    "Proj_LoS",
    "Slide_W8",
    "Slide_W32",
    "WinMean_K4_Base",
    "Lin_Extrap_2Step",
    "Phase_Extrap_K4",
    "Phase_Extrap_K8",
    "Derot_Phase_K",
)

PER_USER_BASELINES: Tuple[str, ...] = ("LS_PerUser_K",)

ALL_BASELINES: Tuple[str, ...] = SCALABLE_BASELINES + PER_USER_BASELINES

RIDGE_GRID: Tuple[float, ...] = (1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)


def compute_mse_metrics(y_pred: np.ndarray, y_true: np.ndarray) -> Dict[str, float]:
    """Compute raw MSE and yardstick-normalized MSE (MSE / SIG2)."""
    diff = y_pred.astype(np.float64) - y_true.astype(np.float64)
    raw_mse = float(np.mean(diff ** 2))
    return {
        "mse": raw_mse,
        "norm_mse": raw_mse / SIG2,
    }


def oracle_ar1_bound(rho: float, mode: str = "ar1") -> Dict[str, object]:
    """Theoretical MMSE lower bound for noiseless stationary AR(1) (not a method)."""
    raw_mse = (1.0 - rho) * SIG2
    if rho == 0.0 or mode == "rand_los":
        label = "oracle (LoS known), not a method"
    else:
        label = "oracle bound, not a method"
    return {
        "label": label,
        "mse": raw_mse,
        "norm_mse": 1.0 - rho,
    }


def steady_state_kalman_ar1_bound(rho: float, snr_db: float) -> Dict[str, object]:
    """
    Steady-state discrete-time Kalman filter MMSE bound for AR(1) + AWGN:
      P = rho * (P - P^2 / (P + r)) + (1 - rho),  r = 10^(-SNR_dB / 10)
    where P is normalized to SIG2 = 1 (assumes unlimited observation history).
    """
    if math.isinf(snr_db):
        p_norm = 1.0 - rho
    else:
        r = 10.0 ** (-snr_db / 10.0)
        b_coef = (1.0 - rho) * (r - 1.0)
        c_coef = -(1.0 - rho) * r
        p_norm = 0.5 * (-b_coef + math.sqrt(b_coef * b_coef - 4.0 * c_coef))
    return {
        "label": "Kalman bound (assumes unlimited history)",
        "mse": p_norm * SIG2,
        "norm_mse": p_norm,
    }


def regime_floor_bound(mode: str, rho: float = 0.9) -> Dict[str, object]:
    """Theoretical minimum achievable MSE floor for non-stationary or noiseless regimes."""
    if mode == "doppler":
        p_norm = 1.0 - rho
        return {
            "label": "floor (not a method)",
            "mse": p_norm * SIG2,
            "norm_mse": p_norm,
        }
    if mode == "jakes":
        return {
            "label": "floor (not a method)",
            "mse": 0.0,
            "norm_mse": 0.0,
        }
    return oracle_ar1_bound(rho, mode=mode)


def _ri_to_complex(x: np.ndarray) -> np.ndarray:
    """Convert (..., 2) float array to complex128 array (...,)."""
    return x[..., 0].astype(np.float64) + 1j * x[..., 1].astype(np.float64)


def _complex_to_ri(z: np.ndarray) -> np.ndarray:
    """Convert complex array (...,) to float32 array (..., 2)."""
    out = np.empty(z.shape + (2,), dtype=np.float32)
    out[..., 0] = z.real.astype(np.float32)
    out[..., 1] = z.imag.astype(np.float32)
    return out


def _ring_project_mean(x: np.ndarray, radius: float, eps: float = 1e-8) -> np.ndarray:
    """
    Project window mean of X (N, K, U, 2) onto complex circle of given radius.
    Returns float64 array of shape (N, U, 2).
    """
    x_mean = np.mean(x.astype(np.float64), axis=1)
    z_mean = _ri_to_complex(x_mean)
    mag = np.maximum(np.abs(z_mean), eps)
    proj = radius * (z_mean / mag)
    out = np.empty_like(x_mean)
    out[..., 0] = proj.real
    out[..., 1] = proj.imag
    return out


def _build_shared_features(
    x: np.ndarray,
    ring_radius: Optional[float] = None,
) -> np.ndarray:
    """
    Build user-independent design matrix of shape (N * U, P):
      - Base features: 2*K flattened lags + bias (P = 2*K + 1)
      - If ring_radius is set: 2*K flattened lags + 2 ring-projected mean + bias (P = 2*K + 3)
    """
    n_samples, k_lags, u_users, _ = x.shape
    lags_flat = np.transpose(x.astype(np.float64), (0, 2, 1, 3)).reshape(
        n_samples * u_users, 2 * k_lags
    )
    ones = np.ones((n_samples * u_users, 1), dtype=np.float64)

    if ring_radius is None:
        return np.hstack([lags_flat, ones])

    ring_feat = _ring_project_mean(x, radius=ring_radius).reshape(n_samples * u_users, 2)
    return np.hstack([lags_flat, ring_feat, ones])


def _fit_shared_ridge(
    phi_tr: np.ndarray,
    y_tr: np.ndarray,
    phi_va: np.ndarray,
    y_va: np.ndarray,
    ridge_grid: Sequence[float] = RIDGE_GRID,
) -> np.ndarray:
    """
    Fit shared ridge regression W of shape (P, 2) on training set, selecting lambda on val set.
    Intercept column (last column) is left unpenalized.
    """
    n_tr, u_users, _ = y_tr.shape
    n_va = y_va.shape[0]
    y_tr_flat = y_tr.astype(np.float64).reshape(n_tr * u_users, 2)
    y_va_flat = y_va.astype(np.float64).reshape(n_va * u_users, 2)

    p_dim = phi_tr.shape[1]
    gram = phi_tr.T @ phi_tr
    rhs = phi_tr.T @ y_tr_flat

    reg = np.eye(p_dim, dtype=np.float64)
    reg[-1, -1] = 0.0

    best_mse = float("inf")
    best_w = np.zeros((p_dim, 2), dtype=np.float64)

    for lam in ridge_grid:
        w = np.linalg.solve(gram + lam * reg, rhs)
        val_pred = phi_va @ w
        val_mse = float(np.mean((val_pred - y_va_flat) ** 2))
        if val_mse < best_mse:
            best_mse = val_mse
            best_w = w
    return best_w


def _predict_shared(phi: np.ndarray, w: np.ndarray, n_samples: int, u_users: int) -> np.ndarray:
    """Predict and reshape (N * U, 2) back to (N, U, 2) float32."""
    pred = (phi @ w).reshape(n_samples, u_users, 2)
    return pred.astype(np.float32)


def _fit_per_user_ridge(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    ridge_grid: Sequence[float] = RIDGE_GRID,
) -> np.ndarray:
    """
    Fit K-matched per-user ridge regression weights W_u of shape (U, 2*K + 1, 2).
    Solved in vectorized batched form across all U users simultaneously.
    """
    n_tr, k_lags, u_users, _ = x_tr.shape
    p_dim = 2 * k_lags + 1

    def _make_user_design(x: np.ndarray) -> np.ndarray:
        n = x.shape[0]
        feats = np.transpose(x.astype(np.float64), (2, 0, 1, 3)).reshape(u_users, n, 2 * k_lags)
        ones = np.ones((u_users, n, 1), dtype=np.float64)
        return np.concatenate([feats, ones], axis=-1)

    z_tr = _make_user_design(x_tr)
    z_va = _make_user_design(x_va)
    yt_u = np.transpose(y_tr.astype(np.float64), (1, 0, 2))
    yv_u = np.transpose(y_va.astype(np.float64), (1, 0, 2))

    gram = np.einsum("uni,unj->uij", z_tr, z_tr)
    rhs = np.einsum("uni,unj->uij", z_tr, yt_u)

    reg = np.eye(p_dim, dtype=np.float64)
    reg[-1, -1] = 0.0

    best_mse = float("inf")
    best_w = np.zeros((u_users, p_dim, 2), dtype=np.float64)

    for lam in ridge_grid:
        w_u = np.linalg.solve(gram + lam * reg[None, :, :], rhs)
        pred_va = np.einsum("uni,uij->unj", z_va, w_u)
        val_mse = float(np.mean((pred_va - yv_u) ** 2))
        if val_mse < best_mse:
            best_mse = val_mse
            best_w = w_u

    return best_w


def _predict_per_user(x: np.ndarray, w_u: np.ndarray) -> np.ndarray:
    """Predict using per-user weights W_u (U, 2*K + 1, 2) on X (N, K, U, 2)."""
    n_samples, k_lags, u_users, _ = x.shape
    feats = np.transpose(x.astype(np.float64), (2, 0, 1, 3)).reshape(u_users, n_samples, 2 * k_lags)
    ones = np.ones((u_users, n_samples, 1), dtype=np.float64)
    z = np.concatenate([feats, ones], axis=-1)
    pred_u = np.einsum("uni,uij->unj", z, w_u)
    return np.transpose(pred_u, (1, 0, 2)).astype(np.float32)


def _extract_causal_windows_range(
    g_obs: np.ndarray,
    window_len: int,
    start_target: int,
    end_target: int,
) -> np.ndarray:
    """Extract strictly causal past windows of length `window_len` for targets [start..end]."""
    n_samples = end_target - start_target + 1
    u_users = g_obs.shape[1]
    out = np.empty((n_samples, window_len, u_users, 2), dtype=np.float32)
    for idx, t_target in enumerate(range(start_target, end_target + 1)):
        out[idx] = g_obs[t_target - window_len : t_target]
    return out


def _phase_extrapolate_window(win: np.ndarray) -> np.ndarray:
    """
    Constant-amplitude linear-phase extrapolation on causal window `win` (N, W, U, 2).
    Uses lag-1 complex autocorrelation angle to avoid 2*pi phase-wrapping discontinuities.
    """
    z = _ri_to_complex(win)
    amp = np.mean(np.abs(z), axis=1)
    r1 = np.sum(z[:, 1:, :] * np.conj(z[:, :-1, :]), axis=1)
    dphi = np.angle(r1)
    last_phase = np.angle(z[:, -1, :])
    z_pred = amp * np.exp(1j * (last_phase + dphi))
    return _complex_to_ri(z_pred)


def _derot_phase_basis(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute complex derotated-and-rerotated basis terms (g1, g2) of shape (N, U) for X (N, K, U, 2):
      theta = angle( sum_{k=1..K-1} z[k] * conj(z[k-1]) )
      d[k]  = z[k] * exp(-1j * k * theta)
      g1    = exp(1j * K * theta) * d[K-1]
      g2    = exp(1j * K * theta) * mean_k(d[k])
    """
    n_samples, k_lags, u_users, _ = x.shape
    z = _ri_to_complex(x)  # (N, K, U)
    if k_lags >= 2:
        r1 = np.sum(z[:, 1:, :] * np.conj(z[:, :-1, :]), axis=1)
        theta = np.angle(r1)  # (N, U)
    else:
        theta = np.zeros((n_samples, u_users), dtype=np.float64)

    k_idx = np.arange(k_lags, dtype=np.float64)[None, :, None]
    d = z * np.exp(-1j * k_idx * theta[:, None, :])
    rot_k = np.exp(1j * float(k_lags) * theta)
    g1 = rot_k * d[:, -1, :]
    g2 = rot_k * np.mean(d, axis=1)
    return g1, g2


def fit_derot_phase_k(x_tr: np.ndarray, y_tr: np.ndarray) -> Tuple[float, float]:
    """
    Fit real scalars (a, b) for Derot_Phase_K by linear least squares on TRAIN data only
    (stacking real and imaginary parts across all training frames and users).
    """
    g1, g2 = _derot_phase_basis(x_tr)
    y_z = _ri_to_complex(y_tr)

    col1 = np.concatenate([g1.real.ravel(), g1.imag.ravel()])
    col2 = np.concatenate([g2.real.ravel(), g2.imag.ravel()])
    design = np.column_stack([col1, col2])
    target_vec = np.concatenate([y_z.real.ravel(), y_z.imag.ravel()])

    coeffs, _, _, _ = np.linalg.lstsq(design, target_vec, rcond=None)
    return float(coeffs[0]), float(coeffs[1])


def predict_derot_phase_k(x: np.ndarray, a: float, b: float) -> np.ndarray:
    """Predict next frame using Derot_Phase_K with fitted real scalars (a, b)."""
    g1, g2 = _derot_phase_basis(x)
    z_pred = a * g1 + b * g2
    return _complex_to_ri(z_pred)


def evaluate_all_baselines_for_seed(
    s: int,
    cfg: Optional[ChannelConfig] = None,
    k_lags: int = 1,
) -> Dict[str, Dict[str, Optional[Dict[str, float]]]]:
    """
    Fit and evaluate all 14 baselines on paired seed index `s` (in=100+s, new=300+s).

    Returns:
        results[model_name][split_name] -> {"mse": float, "norm_mse": float} or None
        where split_name in {"val", "same", "shuffled", "new"}.
    """
    if cfg is None:
        cfg = ChannelConfig()

    g_obs_in, g_clean_in, _ = generate_channel(seed=100 + s, cfg=cfg)
    splits_in = make_chronological_splits(g_obs_in, g_clean_in, k_lags=k_lags)

    g_obs_new, g_clean_new, _ = generate_channel(seed=300 + s, cfg=cfg)
    splits_new = make_chronological_splits(g_obs_new, g_clean_new, k_lags=k_lags)

    x_tr, y_tr = splits_in["X_train"], splits_in["Y_train"]
    x_va, y_va = splits_in["X_val"], splits_in["Y_val"]
    x_te, y_te = splits_in["X_test"], splits_in["Y_test"]
    x_new, y_new = splits_new["X_test"], splits_new["Y_test"]

    x_shuf, perm, inv_perm = permute_users_test(x_te, perm_seed=10_000 + s)

    n_va = x_va.shape[0]
    n_te, _, u_users, _ = x_te.shape
    results: Dict[str, Dict[str, Optional[Dict[str, float]]]] = {}

    def _record_scalable(
        name: str,
        pred_val: np.ndarray,
        pred_same: np.ndarray,
        pred_shuf_raw: np.ndarray,
        pred_new: np.ndarray,
    ) -> None:
        pred_shuf_aligned = pred_shuf_raw[:, inv_perm, :]
        results[name] = {
            "val": compute_mse_metrics(pred_val, y_va),
            "same": compute_mse_metrics(pred_same, y_te),
            "shuffled": compute_mse_metrics(pred_shuf_aligned, y_te),
            "new": compute_mse_metrics(pred_new, y_new),
        }

    # 1. Copy_Prev
    _record_scalable(
        "Copy_Prev",
        x_va[:, -1, :, :],
        x_te[:, -1, :, :],
        x_shuf[:, -1, :, :],
        x_new[:, -1, :, :],
    )

    # 2. Lin_Global (1-lag shared linear + bias across all users)
    phi_tr_1 = _build_shared_features(x_tr[:, -1:, :, :])
    phi_va_1 = _build_shared_features(x_va[:, -1:, :, :])
    w_lin1 = _fit_shared_ridge(phi_tr_1, y_tr, phi_va_1, y_va)
    _record_scalable(
        "Lin_Global",
        _predict_shared(phi_va_1, w_lin1, n_va, u_users),
        _predict_shared(_build_shared_features(x_te[:, -1:, :, :]), w_lin1, n_te, u_users),
        _predict_shared(_build_shared_features(x_shuf[:, -1:, :, :]), w_lin1, n_te, u_users),
        _predict_shared(_build_shared_features(x_new[:, -1:, :, :]), w_lin1, n_te, u_users),
    )

    # 3. CF_Shared_LS (2K features + bias)
    phi_tr_k = _build_shared_features(x_tr)
    phi_va_k = _build_shared_features(x_va)
    w_cf_k = _fit_shared_ridge(phi_tr_k, y_tr, phi_va_k, y_va)
    _record_scalable(
        "CF_Shared_LS",
        _predict_shared(phi_va_k, w_cf_k, n_va, u_users),
        _predict_shared(_build_shared_features(x_te), w_cf_k, n_te, u_users),
        _predict_shared(_build_shared_features(x_shuf), w_cf_k, n_te, u_users),
        _predict_shared(_build_shared_features(x_new), w_cf_k, n_te, u_users),
    )

    # 4. CF_LS_Kproj (2K frames + ring projection at known LOS_AMP prior + bias)
    phi_tr_kp = _build_shared_features(x_tr, ring_radius=LOS_AMP)
    phi_va_kp = _build_shared_features(x_va, ring_radius=LOS_AMP)
    w_cf_kp = _fit_shared_ridge(phi_tr_kp, y_tr, phi_va_kp, y_va)
    _record_scalable(
        "CF_LS_Kproj",
        _predict_shared(phi_va_kp, w_cf_kp, n_va, u_users),
        _predict_shared(_build_shared_features(x_te, ring_radius=LOS_AMP), w_cf_kp, n_te, u_users),
        _predict_shared(_build_shared_features(x_shuf, ring_radius=LOS_AMP), w_cf_kp, n_te, u_users),
        _predict_shared(_build_shared_features(x_new, ring_radius=LOS_AMP), w_cf_kp, n_te, u_users),
    )

    # 5. CF_LS_Kproj_EstR (2K frames + ring projection at training-estimated radius + bias)
    est_r = float(np.mean(np.abs(_ri_to_complex(x_tr))))
    phi_tr_ke = _build_shared_features(x_tr, ring_radius=est_r)
    phi_va_ke = _build_shared_features(x_va, ring_radius=est_r)
    w_cf_ke = _fit_shared_ridge(phi_tr_ke, y_tr, phi_va_ke, y_va)
    _record_scalable(
        "CF_LS_Kproj_EstR",
        _predict_shared(phi_va_ke, w_cf_ke, n_va, u_users),
        _predict_shared(_build_shared_features(x_te, ring_radius=est_r), w_cf_ke, n_te, u_users),
        _predict_shared(_build_shared_features(x_shuf, ring_radius=est_r), w_cf_ke, n_te, u_users),
        _predict_shared(_build_shared_features(x_new, ring_radius=est_r), w_cf_ke, n_te, u_users),
    )

    # 6. Proj_LoS
    _record_scalable(
        "Proj_LoS",
        _ring_project_mean(x_va, radius=LOS_AMP).astype(np.float32),
        _ring_project_mean(x_te, radius=LOS_AMP).astype(np.float32),
        _ring_project_mean(x_shuf, radius=LOS_AMP).astype(np.float32),
        _ring_project_mean(x_new, radius=LOS_AMP).astype(np.float32),
    )

    # Causal history windows for Val [461..560] and Test [561..659]
    win32_va = _extract_causal_windows_range(g_obs_in, 32, TRAIN_END_TARGET + 1, VAL_END_TARGET)
    win32_in = _extract_causal_windows_range(g_obs_in, 32, VAL_END_TARGET + 1, TEST_END_TARGET)
    win32_new = _extract_causal_windows_range(g_obs_new, 32, VAL_END_TARGET + 1, TEST_END_TARGET)
    win32_shuf = win32_in[:, :, perm, :]

    # 7. Slide_W8
    _record_scalable(
        "Slide_W8",
        np.mean(win32_va[:, -8:, :, :], axis=1),
        np.mean(win32_in[:, -8:, :, :], axis=1),
        np.mean(win32_shuf[:, -8:, :, :], axis=1),
        np.mean(win32_new[:, -8:, :, :], axis=1),
    )

    # 8. Slide_W32
    _record_scalable(
        "Slide_W32",
        np.mean(win32_va, axis=1),
        np.mean(win32_in, axis=1),
        np.mean(win32_shuf, axis=1),
        np.mean(win32_new, axis=1),
    )

    # 9. WinMean_K4_Base
    _record_scalable(
        "WinMean_K4_Base",
        np.mean(win32_va[:, -4:, :, :], axis=1),
        np.mean(win32_in[:, -4:, :, :], axis=1),
        np.mean(win32_shuf[:, -4:, :, :], axis=1),
        np.mean(win32_new[:, -4:, :, :], axis=1),
    )

    # 10. Lin_Extrap_2Step
    _record_scalable(
        "Lin_Extrap_2Step",
        2.0 * win32_va[:, -1, :, :] - win32_va[:, -2, :, :],
        2.0 * win32_in[:, -1, :, :] - win32_in[:, -2, :, :],
        2.0 * win32_shuf[:, -1, :, :] - win32_shuf[:, -2, :, :],
        2.0 * win32_new[:, -1, :, :] - win32_new[:, -2, :, :],
    )

    # 11. Phase_Extrap_K4
    _record_scalable(
        "Phase_Extrap_K4",
        _phase_extrapolate_window(win32_va[:, -4:, :, :]),
        _phase_extrapolate_window(win32_in[:, -4:, :, :]),
        _phase_extrapolate_window(win32_shuf[:, -4:, :, :]),
        _phase_extrapolate_window(win32_new[:, -4:, :, :]),
    )

    # 12. Phase_Extrap_K8
    _record_scalable(
        "Phase_Extrap_K8",
        _phase_extrapolate_window(win32_va[:, -8:, :, :]),
        _phase_extrapolate_window(win32_in[:, -8:, :, :]),
        _phase_extrapolate_window(win32_shuf[:, -8:, :, :]),
        _phase_extrapolate_window(win32_new[:, -8:, :, :]),
    )

    # 13. Derot_Phase_K (per-user Doppler derotation + LS-fitted real scalars a, b on TRAIN)
    a_dp, b_dp = fit_derot_phase_k(x_tr, y_tr)
    _record_scalable(
        "Derot_Phase_K",
        predict_derot_phase_k(x_va, a_dp, b_dp),
        predict_derot_phase_k(x_te, a_dp, b_dp),
        predict_derot_phase_k(x_shuf, a_dp, b_dp),
        predict_derot_phase_k(x_new, a_dp, b_dp),
    )

    # 14. LS_PerUser_K (Same-User split only; N/A on shuffled & new users)
    w_pu = _fit_per_user_ridge(x_tr, y_tr, x_va, y_va)
    pred_pu_val = _predict_per_user(x_va, w_pu)
    pred_pu_same = _predict_per_user(x_te, w_pu)
    results["LS_PerUser_K"] = {
        "val": compute_mse_metrics(pred_pu_val, y_va),
        "same": compute_mse_metrics(pred_pu_same, y_te),
        "shuffled": None,
        "new": None,
    }

    return results