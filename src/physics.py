"""
Physics-grounded LEO satellite downlink CSI generator and leakage-free data splitter.

Reference parameters aligned with Bhandari et al., IEEE JSAC Vol. 42, No. 5, May 2024:
- U = 45 users, D = 660 frames (1 frame/sec over an 11-minute LEO earth-fixed pass)
- Rician K-factor KAPPA = 10.0 (10 dB), small-scale power ALPHA_U = 0.231
- Single normalization yardstick: SIG2 = ALPHA_U / (2 * (KAPPA + 1)) = 0.010500
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

# =============================================================================
# Physical Constants (Single Source of Truth)
# =============================================================================
U: int = 45
D: int = 660
KAPPA: float = 10.0
ALPHA_U: float = 0.231

LOS_AMP: float = math.sqrt(ALPHA_U * KAPPA / (KAPPA + 1.0))      # ~0.458258
SIG_VAL: float = math.sqrt(ALPHA_U / (2.0 * (KAPPA + 1.0)))      # ~0.102470
SIG2: float = SIG_VAL ** 2                                        # = 0.010500

TRAIN_END_TARGET: int = 460   # Targets 1..460 -> 460 frames for K=1
VAL_END_TARGET: int = 560     # Targets 461..560 -> 100 frames
TEST_END_TARGET: int = 659    # Targets 561..659 -> 99 frames


@dataclass(frozen=True)
class ChannelConfig:
    """Configuration for a single LEO channel realization."""
    mode: str = "ar1"             # "ar1" | "rand_los" | "doppler" | "jakes"
    rho: float = 0.9              # Temporal correlation for Gauss-Markov NLoS
    snr_db: float = float("inf")  # Observation SNR in dB relative to SIG2
    fd_max: float = 0.05          # Max normalized Doppler (cycles/frame) for "doppler"
    fd_jakes: float = 0.1         # Doppler frequency (Hz) for 16-oscillator Jakes
    n_oscillators: int = 16       # Number of sinusoids in Jakes NLoS model
    u_users: int = U
    d_frames: int = D


def _complex_to_ri(g: np.ndarray) -> np.ndarray:
    """Convert complex array of shape (...,) to real/imag float32 tensor (..., 2)."""
    out = np.empty(g.shape + (2,), dtype=np.float32)
    out[..., 0] = g.real.astype(np.float32)
    out[..., 1] = g.imag.astype(np.float32)
    return out


def _generate_ar1_nlos(
    rng: np.random.Generator,
    d_frames: int,
    u_users: int,
    rho: float,
) -> np.ndarray:
    """Generate stationary Gauss-Markov AR(1) complex NLoS fading of shape (D, U)."""
    if not (0.0 <= rho <= 1.0):
        raise ValueError(f"rho must be in [0, 1], got {rho}")

    nlos = np.empty((d_frames, u_users), dtype=np.complex128)
    nlos[0] = SIG_VAL * (
        rng.standard_normal(u_users) + 1j * rng.standard_normal(u_users)
    )

    if rho == 1.0:
        nlos[1:] = nlos[0]
        return nlos

    sqrt_rho = math.sqrt(rho)
    sqrt_innov = SIG_VAL * math.sqrt(1.0 - rho)
    innov_r = rng.standard_normal((d_frames - 1, u_users))
    innov_i = rng.standard_normal((d_frames - 1, u_users))
    innov = sqrt_innov * (innov_r + 1j * innov_i)

    for t in range(1, d_frames):
        nlos[t] = sqrt_rho * nlos[t - 1] + innov[t - 1]
    return nlos


def _generate_jakes_nlos(
    rng: np.random.Generator,
    d_frames: int,
    u_users: int,
    fd_hz: float = 0.1,
    n_osc: int = 16,
) -> np.ndarray:
    """
    Generate 16-oscillator sum-of-sinusoids Jakes Rayleigh fading of shape (D, U).

    Uses randomized arrival angles and independent initial phases per oscillator
    so E[Re^2] = E[Im^2] = SIG2 = 0.010500 and temporal ACF follows J_0(2*pi*fd*tau).
    """
    t = np.arange(d_frames, dtype=np.float64)[:, None, None]  # (D, 1, 1)
    m = np.arange(1, n_osc + 1, dtype=np.float64)[None, None, :]  # (1, 1, M)

    theta_u = rng.uniform(-math.pi, math.pi, size=(1, u_users, 1))
    alpha_um = (2.0 * math.pi * m - math.pi + theta_u) / (4.0 * n_osc)

    psi_i = rng.uniform(0.0, 2.0 * math.pi, size=(1, u_users, n_osc))
    psi_q = rng.uniform(0.0, 2.0 * math.pi, size=(1, u_users, n_osc))

    scale = SIG_VAL * math.sqrt(2.0 / n_osc)
    phase_arg = 2.0 * math.pi * fd_hz * t * np.cos(alpha_um)
    re = scale * np.sum(np.cos(phase_arg + psi_i), axis=-1)
    im = scale * np.sum(np.sin(phase_arg + psi_q), axis=-1)
    return re + 1j * im


def generate_channel(
    seed: int,
    cfg: ChannelConfig | None = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """
    Generate clean target channel G_clean and noisy observation G_obs.

    Returns:
        g_obs:   float32 array of shape (D, U, 2) [real, imag] fed into model inputs.
        g_clean: float32 array of shape (D, U, 2) [real, imag] used for ground-truth targets.
        meta:    dict containing per-user LoS amplitudes, initial phases, and Doppler shifts.
    """
    if cfg is None:
        cfg = ChannelConfig()

    rng = np.random.default_rng(seed)
    d_frames, u_users = cfg.d_frames, cfg.u_users
    t_idx = np.arange(d_frames, dtype=np.float64)[:, None]  # (D, 1)

    # 1. Line-of-Sight (LoS) component
    phi_u = rng.uniform(0.0, 2.0 * math.pi, size=(1, u_users))
    fd_u = np.zeros((1, u_users), dtype=np.float64)

    if cfg.mode == "rand_los":
        raw_amp = rng.uniform(0.2, 0.7, size=(1, u_users))
        los_amp_u = raw_amp * (LOS_AMP / np.sqrt(np.mean(raw_amp ** 2)))
    else:
        los_amp_u = np.full((1, u_users), LOS_AMP, dtype=np.float64)

    if cfg.mode == "doppler":
        fd_u = rng.uniform(-cfg.fd_max, cfg.fd_max, size=(1, u_users))

    los = los_amp_u * np.exp(1j * (phi_u + 2.0 * math.pi * fd_u * t_idx))

    # 2. Non-Line-of-Sight (NLoS) component
    if cfg.mode in ("ar1", "rand_los"):
        nlos = _generate_ar1_nlos(rng, d_frames, u_users, cfg.rho)
    elif cfg.mode == "doppler":
        nlos = _generate_ar1_nlos(rng, d_frames, u_users, rho=0.9)
    elif cfg.mode == "jakes":
        nlos = _generate_jakes_nlos(
            rng, d_frames, u_users, fd_hz=cfg.fd_jakes, n_osc=cfg.n_oscillators
        )
    else:
        raise ValueError(f"Unknown channel mode: {cfg.mode}")

    g_clean_c = los + nlos

    # 3. Observation noise (SNR defined relative to single-axis NLoS variance SIG2)
    if math.isinf(cfg.snr_db):
        g_obs_c = g_clean_c.copy()
    else:
        noise_var = SIG2 * (10.0 ** (-cfg.snr_db / 10.0))
        noise_std = math.sqrt(noise_var)
        awgn = noise_std * (
            rng.standard_normal((d_frames, u_users))
            + 1j * rng.standard_normal((d_frames, u_users))
        )
        g_obs_c = g_clean_c + awgn

    meta = {
        "los_amp_u": los_amp_u.squeeze(0).astype(np.float32),
        "phi_u": phi_u.squeeze(0).astype(np.float32),
        "fd_u": fd_u.squeeze(0).astype(np.float32),
    }
    return _complex_to_ri(g_obs_c), _complex_to_ri(g_clean_c), meta


def make_chronological_splits(
    g_obs: np.ndarray,
    g_clean: np.ndarray,
    k_lags: int = 1,
) -> Dict[str, np.ndarray]:
    """
    Slice (D, U, 2) tensors into strictly causal Train / Val / Test windows.

    Target frame indices (1-based frame index t_target):
      - Train: t_target in [k_lags, 460]   -> 460 samples when k_lags == 1
      - Val:   t_target in [461, 560]      -> 100 samples
      - Test:  t_target in [561, 659]      -> 99 samples

    Shapes returned:
      X_*: (N, k_lags, U, 2)
      Y_*: (N, U, 2)
    """
    if k_lags < 1 or k_lags > TRAIN_END_TARGET:
        raise ValueError(f"k_lags must be in [1, {TRAIN_END_TARGET}], got {k_lags}")
    if g_obs.shape != g_clean.shape or g_obs.shape[0] != D:
        raise ValueError(f"Expected shape ({D}, U, 2), got {g_obs.shape}")

    def _build_range(start_target: int, end_target: int) -> Tuple[np.ndarray, np.ndarray]:
        n_samples = end_target - start_target + 1
        u_users = g_obs.shape[1]
        x = np.empty((n_samples, k_lags, u_users, 2), dtype=np.float32)
        y = np.empty((n_samples, u_users, 2), dtype=np.float32)
        for idx, t_target in enumerate(range(start_target, end_target + 1)):
            x[idx] = g_obs[t_target - k_lags : t_target]
            y[idx] = g_clean[t_target]
        return x, y

    x_tr, y_tr = _build_range(k_lags, TRAIN_END_TARGET)
    x_va, y_va = _build_range(TRAIN_END_TARGET + 1, VAL_END_TARGET)
    x_te, y_te = _build_range(VAL_END_TARGET + 1, TEST_END_TARGET)

    return {
        "X_train": x_tr,
        "Y_train": y_tr,
        "X_val": x_va,
        "Y_val": y_va,
        "X_test": x_te,
        "Y_test": y_te,
    }


def permute_users_test(
    x_test: np.ndarray,
    perm_seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Randomly permute the U user rows of X_test (N, K, U, 2) for Shuffled-User evaluation.

    Returns:
        x_shuf:   permuted inputs of shape (N, K, U, 2)
        perm:     index array such that x_shuf[:, :, i, :] == x_test[:, :, perm[i], :]
        inv_perm: inverse index array such that pred_shuf[:, inv_perm, :] aligns with Y_test
    """
    u_users = x_test.shape[2]
    rng = np.random.default_rng(perm_seed)
    perm = rng.permutation(u_users)
    inv_perm = np.argsort(perm)
    x_shuf = x_test[:, :, perm, :].copy()
    return x_shuf, perm, inv_perm


def build_paired_seed_dataset(
    s: int,
    cfg: ChannelConfig | None = None,
    k_lags: int = 1,
) -> Dict[str, np.ndarray]:
    """
    Build the exact three-way paired dataset for seed index s in 0..9:
      - In-distribution draw: seed = 100 + s -> Train, Val, Same-User Test, Shuffled-User Test
      - Out-of-distribution draw: seed = 300 + s -> New-User Test (last 99 frames)
    """
    if cfg is None:
        cfg = ChannelConfig()

    seed_in = 100 + s
    seed_new = 300 + s

    g_obs_in, g_clean_in, meta_in = generate_channel(seed=seed_in, cfg=cfg)
    splits_in = make_chronological_splits(g_obs_in, g_clean_in, k_lags=k_lags)

    g_obs_new, g_clean_new, meta_new = generate_channel(seed=seed_new, cfg=cfg)
    splits_new = make_chronological_splits(g_obs_new, g_clean_new, k_lags=k_lags)

    x_shuf, perm, inv_perm = permute_users_test(
        splits_in["X_test"], perm_seed=10_000 + s
    )

    return {
        **splits_in,
        "X_test_shuf": x_shuf,
        "perm": perm,
        "inv_perm": inv_perm,
        "X_test_new": splits_new["X_test"],
        "Y_test_new": splits_new["Y_test"],
        "meta_in": meta_in,
        "meta_new": meta_new,
    }