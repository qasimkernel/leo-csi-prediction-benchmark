"""
PyTorch neural architectures, whitened linear training, 3-restart validation selection,
cosine LR schedule, dead-ReLU forensics, and 8-section benchmark runner.

Architectural notes on Bhandari et al. (IEEE JSAC Vol. 42, No. 5, May 2024, Sec. IV-B):
- Paper_CNN (BhandariCNN): single-channel input (B, 1, U, 2) for K=1 (or (B, K, U, 2)
  for K>1) where columns 0 and 1 are Re(G) and Im(G), 9,670 parameters at K=1, and linear
  output (no Tanh). Its flattened Linear(88, 90) head binds output slots to fixed training
  user indices, memorizing the 45 training users' static LoS phasors mu_u^train. Because
  LOS_AMP^2 / SIG2 = 0.21 / 0.0105 = 20.0, evaluating a user-index-coupled head on independent
  unseen users (seed=300+s) yields E[|mu_u^train - mu_u^new|^2] / (2*SIG2) + 1 = 21.0 NMSE.
- Paper_CNN_Skip: adds a zero-initialized residual skip from the last input frame
  (y_hat = x_last + Paper_CNN(x_std)).
- Shared_CNN: applies identical {16, 8, 4} conv filters independently to each user's (K, 2)
  trajectory (strictly permutation-equivariant across users).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from src.baselines import (
    ALL_BASELINES,
    compute_mse_metrics,
    evaluate_all_baselines_for_seed,
    oracle_ar1_bound,
    regime_floor_bound,
    steady_state_kalman_ar1_bound,
)
from src.physics import (
    D,
    SIG2,
    TEST_END_TARGET,
    TRAIN_END_TARGET,
    VAL_END_TARGET,
    ChannelConfig,
    U,
    build_paired_seed_dataset,
    generate_channel,
    permute_users_test,
)

LR_GRID: Tuple[float, ...] = (1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1)
QUICK_LR: float = 3e-3
DEFAULT_STEPS: int = 3000
DEFAULT_RESTARTS: int = 3
VAL_INTERVAL: int = 100
EARLY_STOP_PATIENCE_CHECKS: int = 10
DEFAULT_BATCH_SIZE: int = 8

PER_USER_NEURAL_MODELS = {"Res_PerUser"}


# =============================================================================
# Neural Architectures
# =============================================================================

class BhandariCNN(nn.Module):
    """
    2D-CNN reconstruction of Bhandari et al., IEEE JSAC Vol. 42, No. 5, May 2024 (Fig. 3):
    - Input shape: (B, K, U, 2) -> (B, 1, 45, 2) for K=1 (real/imag as the 2 columns)
    - Conv2d(K->16, 3x3) + ReLU + MaxPool2d(2,2) + Dropout(0.4) + BatchNorm2d(16)
    - Conv2d(16->8, 3x3) + ReLU + MaxPool2d(1,1) + BatchNorm2d(8)
    - Conv2d(8->4, 3x3) + ReLU
    - Flatten(88) -> Linear(88, 90) (9,670 total parameters at K=1, no output Tanh)
    """

    def __init__(
        self,
        k_lags: int = 1,
        u_users: int = U,
        use_pool: bool = True,
        use_drop: bool = True,
        use_bn: bool = True,
        use_tanh: bool = False,
        zero_init_head: bool = False,
    ) -> None:
        super().__init__()
        self.u_users = u_users
        in_ch = k_lags

        self.conv1 = nn.Conv2d(in_ch, 16, kernel_size=3, stride=1, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2) if use_pool else nn.Identity()
        self.drop1 = nn.Dropout(p=0.4) if use_drop else nn.Identity()
        self.bn1 = nn.BatchNorm2d(16) if use_bn else nn.Identity()

        self.conv2 = nn.Conv2d(16, 8, kernel_size=3, stride=1, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(kernel_size=1, stride=1) if use_pool else nn.Identity()
        self.bn2 = nn.BatchNorm2d(8) if use_bn else nn.Identity()

        self.conv3 = nn.Conv2d(8, 4, kernel_size=3, stride=1, padding=1)
        self.relu3 = nn.ReLU()

        if use_pool:
            h_out = u_users // 2  # 45 // 2 = 22
            w_out = 1             # 2 // 2 = 1
        else:
            h_out = u_users
            w_out = 2

        flat_dim = 4 * h_out * w_out
        self.fc = nn.Linear(flat_dim, 2 * u_users)
        if zero_init_head:
            nn.init.zeros_(self.fc.weight)
            nn.init.zeros_(self.fc.bias)
        self.out_act = nn.Tanh() if use_tanh else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.bn1(self.drop1(self.pool1(self.relu1(self.conv1(x)))))
        z = self.bn2(self.pool2(self.relu2(self.conv2(z))))
        z = self.relu3(self.conv3(z))
        z = z.reshape(z.size(0), -1)
        out = self.out_act(self.fc(z))
        return out.view(x.size(0), self.u_users, 2)


class PaperCNNSkip(nn.Module):
    """
    Residual diagnostic variant: output = last input frame + Paper_CNN(x_std),
    with zero-initialized final linear layer so training begins at Copy_Prev.
    """

    def __init__(self, k_lags: int = 1, u_users: int = U) -> None:
        super().__init__()
        self.cnn = BhandariCNN(
            k_lags=k_lags,
            u_users=u_users,
            use_pool=True,
            use_drop=True,
            use_bn=True,
            use_tanh=False,
            zero_init_head=True,
        )

    def forward(self, x_std: torch.Tensor, x_raw: torch.Tensor) -> torch.Tensor:
        x_last = x_raw[:, -1, :, :]
        return x_last + self.cnn(x_std)


class LegacySlotHeadCNN(nn.Module):
    """
    Preserved legacy variant (Paper_CNN_SlotHead_Old) with duplicated real/imag planes
    (B, 2*K, U, 2) and Tanh output activation for explicit before/after comparison.
    """

    def __init__(self, k_lags: int = 1, u_users: int = U) -> None:
        super().__init__()
        self.u_users = u_users
        self.backbone = BhandariCNN(
            k_lags=2 * k_lags,
            u_users=u_users,
            use_pool=True,
            use_drop=True,
            use_bn=True,
            use_tanh=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, k, u, _ = x.shape
        planes: List[torch.Tensor] = []
        for lag in range(k):
            re = x[:, lag, :, 0].unsqueeze(1).unsqueeze(-1).expand(b, 1, u, 2)
            im = x[:, lag, :, 1].unsqueeze(1).unsqueeze(-1).expand(b, 1, u, 2)
            planes.extend([re, im])
        return self.backbone(torch.cat(planes, dim=1))


class SharedWeightCNN(nn.Module):
    """
    User-shared 2D-CNN (Shared_CNN): applies identical {16, 8, 4} convolutional filters
    independently to each user's (K, 2) temporal-complex patch. Strictly permutation-equivariant
    across users (zero cross-user mixing, zero user-index memorization).
    """

    def __init__(self, k_lags: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=(3, 2), stride=1, padding=(1, 0))
        self.relu1 = nn.ReLU()
        self.conv2 = nn.Conv2d(16, 8, kernel_size=(3, 1), stride=1, padding=(1, 0))
        self.relu2 = nn.ReLU()
        self.conv3 = nn.Conv2d(8, 4, kernel_size=(3, 1), stride=1, padding=(1, 0))
        self.relu3 = nn.ReLU()
        self.head = nn.Linear(4 * k_lags, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, k, u, _ = x.shape
        z = x.permute(0, 2, 1, 3).reshape(b * u, 1, k, 2)
        z = self.relu1(self.conv1(z))
        z = self.relu2(self.conv2(z))
        z = self.relu3(self.conv3(z))
        out = self.head(z.reshape(b * u, 4 * k))
        return out.view(b, u, 2)


class PureConvNet(nn.Module):
    """
    3-layer convolutional network on (B, K, U, 2) without BatchNorm, Dropout, or Tanh,
    plus optional MaxPool2d diagnostic (Add_Only_Pool) and ReLU sparsity probes.
    """

    def __init__(
        self,
        k_lags: int = 1,
        u_users: int = U,
        kernel_size: int = 3,
        add_only_pool: bool = False,
    ) -> None:
        super().__init__()
        self.u_users = u_users
        self.add_only_pool = add_only_pool
        in_ch = k_lags
        pad = kernel_size // 2

        self.conv1 = nn.Conv2d(in_ch, 16, kernel_size=kernel_size, stride=1, padding=pad)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2) if add_only_pool else nn.Identity()

        self.conv2 = nn.Conv2d(16, 8, kernel_size=kernel_size, stride=1, padding=pad)
        self.relu2 = nn.ReLU()

        self.conv3 = nn.Conv2d(8, 4, kernel_size=kernel_size, stride=1, padding=pad)
        self.relu3 = nn.ReLU()

        if add_only_pool:
            h_pool = u_users // 2
            self.head = nn.Sequential(
                nn.Conv2d(4, 2, kernel_size=1),
                nn.Flatten(),
                nn.Linear(2 * h_pool, 2 * u_users),
            )
        else:
            self.head = nn.Conv2d(4, 1, kernel_size=1)

    def forward_with_acts(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        a1 = self.relu1(self.conv1(x))
        p1 = self.pool1(a1)
        a2 = self.relu2(self.conv2(p1))
        a3 = self.relu3(self.conv3(a2))

        if self.add_only_pool:
            out = self.head(a3).view(x.size(0), self.u_users, 2)
        else:
            out = self.head(a3).squeeze(1)
        return out, (a1, a2, a3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.forward_with_acts(x)
        return out


class WhitenedSharedLinearNet(nn.Module):
    """
    Strictly permutation-equivariant user-wise linear model trained on ZCA-whitened
    training features (covariance = I_{2K}, condition number = 1.0) so gradient-based
    optimization eliminates ill-conditioning (e.g. Jakes K=4 condition ~5e5) and matches
    closed-form CF_Shared_LS.
    """

    def __init__(self, k_lags: int = 1) -> None:
        super().__init__()
        dim = 2 * k_lags
        self.register_buffer("w_mean", torch.zeros(dim, dtype=torch.float32))
        self.register_buffer("w_mat", torch.eye(dim, dtype=torch.float32))
        self.proj = nn.Linear(dim, 2)

    def fit_whitener(self, x_train_np: np.ndarray, eps: float = 1e-8) -> None:
        n_tr, k_lags, u_users, _ = x_train_np.shape
        dim = 2 * k_lags
        flat = np.transpose(x_train_np.astype(np.float64), (0, 2, 1, 3)).reshape(
            n_tr * u_users, dim
        )
        mu = np.mean(flat, axis=0)
        centered = flat - mu[None, :]
        cov = (centered.T @ centered) / max(flat.shape[0] - 1, 1)
        eigvals, eigvecs = np.linalg.eigh(cov)
        inv_sqrt = eigvecs @ np.diag(1.0 / np.sqrt(np.maximum(eigvals, eps))) @ eigvecs.T
        self.w_mean.copy_(torch.from_numpy(mu.astype(np.float32)))
        self.w_mat.copy_(torch.from_numpy(inv_sqrt.astype(np.float32)))

    def forward(self, x_raw: torch.Tensor) -> torch.Tensor:
        b, k, u, _ = x_raw.shape
        feat = x_raw.permute(0, 2, 1, 3).reshape(b, u, 2 * k)
        whitened = (feat - self.w_mean) @ self.w_mat
        return self.proj(whitened)


class SharedMLPNet(nn.Module):
    """Strictly permutation-equivariant user-wise 2-layer MLP."""

    def __init__(self, k_lags: int = 1, hidden_dim: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * k_lags, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, k, u, _ = x.shape
        feat = x.permute(0, 2, 1, 3).reshape(b, u, 2 * k)
        return self.net(feat)


class ResidualConvGlobalNet(nn.Module):
    """
    Residual network with cross-user 3x1 spatial convolution + unstandardized skip from last frame.
    Used to compare Res_Global (fixed user order) vs Res_Global_ShufTr (shuffle_users=True).
    """

    def __init__(self, k_lags: int = 1, hidden_ch: int = 16) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(2 * k_lags, hidden_ch, kernel_size=(3, 1), padding=(1, 0))
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(hidden_ch, 2, kernel_size=1)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, x_std: torch.Tensor, x_raw: torch.Tensor) -> torch.Tensor:
        b, k, u, _ = x_std.shape
        x_last = x_raw[:, -1, :, :]
        inp = x_std.permute(0, 1, 3, 2).reshape(b, 2 * k, u, 1)
        delta = self.conv2(self.relu(self.conv1(inp))).squeeze(-1).permute(0, 2, 1)
        return x_last + delta


class ResidualWinMeanNet(nn.Module):
    """
    Window-mean-anchored residual network:
      y_hat = mean(X_raw) + MLP([X_std - mean(X_std), mean(X_std)])
    Separates quasi-static LoS anchor in physical units from standardized NLoS innovation.
    """

    def __init__(self, k_lags: int = 1, hidden_dim: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * k_lags + 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x_std: torch.Tensor, x_raw: torch.Tensor) -> torch.Tensor:
        b, k, u, _ = x_std.shape
        win_mean_raw = x_raw.mean(dim=1)
        win_mean_std = x_std.mean(dim=1)
        centered = (x_std - win_mean_std.unsqueeze(1)).permute(0, 2, 1, 3).reshape(b, u, 2 * k)
        feat = torch.cat([centered, win_mean_std], dim=-1)
        return win_mean_raw + self.net(feat)


class ResidualPerUserNet(nn.Module):
    """
    Per-user residual network with user-specific static offset + shared dynamic MLP.
    Evaluated on Same-User split only (N/A on shuffled & new users).
    """

    def __init__(self, k_lags: int = 1, u_users: int = U, hidden_dim: int = 32) -> None:
        super().__init__()
        self.user_bias = nn.Parameter(torch.zeros(1, u_users, 2))
        self.net = nn.Sequential(
            nn.Linear(2 * k_lags, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x_std: torch.Tensor, x_raw: torch.Tensor) -> torch.Tensor:
        b, k, u, _ = x_std.shape
        x_last = x_raw[:, -1, :, :]
        feat = x_std.permute(0, 2, 1, 3).reshape(b, u, 2 * k)
        return x_last + self.user_bias + self.net(feat)


class StandardizedModelWrapper(nn.Module):
    """
    Wraps any neural backbone with training-set input standardization or ZCA whitening
    (zero data leakage) while forwarding raw inputs to residual/whitened modules.
    """

    def __init__(
        self,
        backbone: nn.Module,
        mean: float = 0.0,
        std: float = 1.0,
        takes_raw_skip: bool = False,
        is_whitened_linear: bool = False,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.takes_raw_skip = takes_raw_skip
        self.is_whitened_linear = is_whitened_linear
        self.register_buffer("in_mean", torch.tensor(float(mean), dtype=torch.float32))
        self.register_buffer("in_std", torch.tensor(float(max(std, 1e-8)), dtype=torch.float32))

    def fit_input_stats(self, x_train_np: np.ndarray) -> None:
        tr_mean = float(np.mean(x_train_np.astype(np.float64)))
        tr_std = float(np.std(x_train_np.astype(np.float64)))
        self.in_mean.fill_(tr_mean)
        self.in_std.fill_(max(tr_std, 1e-8))
        if self.is_whitened_linear and isinstance(self.backbone, WhitenedSharedLinearNet):
            self.backbone.fit_whitener(x_train_np)

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.in_mean) / self.in_std

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.is_whitened_linear:
            return self.backbone(x)
        x_std = self.normalize(x)
        if self.takes_raw_skip:
            return self.backbone(x_std, x)
        return self.backbone(x_std)


# =============================================================================
# Model Registry
# =============================================================================

def build_model(model_name: str, k_lags: int = 1, u_users: int = U) -> StandardizedModelWrapper:
    """Instantiate a standardized/whitened neural model by canonical benchmark name."""
    if model_name in ("Paper_B1_1000steps", "Paper_CNN"):
        return StandardizedModelWrapper(
            BhandariCNN(k_lags=k_lags, u_users=u_users, use_pool=True, use_drop=True, use_bn=True, use_tanh=False)
        )
    if model_name == "Paper_CNN_Skip":
        return StandardizedModelWrapper(
            PaperCNNSkip(k_lags=k_lags, u_users=u_users), takes_raw_skip=True
        )
    if model_name == "Paper_CNN_SlotHead_Old":
        return StandardizedModelWrapper(LegacySlotHeadCNN(k_lags=k_lags, u_users=u_users))
    if model_name == "Shared_CNN":
        return StandardizedModelWrapper(SharedWeightCNN(k_lags=k_lags))
    if model_name == "No_Pool":
        return StandardizedModelWrapper(
            BhandariCNN(k_lags=k_lags, u_users=u_users, use_pool=False, use_drop=True, use_bn=True, use_tanh=False)
        )
    if model_name == "No_Drop":
        return StandardizedModelWrapper(
            BhandariCNN(k_lags=k_lags, u_users=u_users, use_pool=True, use_drop=False, use_bn=True, use_tanh=False)
        )
    if model_name == "No_BN":
        return StandardizedModelWrapper(
            BhandariCNN(k_lags=k_lags, u_users=u_users, use_pool=True, use_drop=True, use_bn=False, use_tanh=False)
        )
    if model_name == "With_Tanh":
        return StandardizedModelWrapper(
            BhandariCNN(k_lags=k_lags, u_users=u_users, use_pool=True, use_drop=True, use_bn=True, use_tanh=True)
        )
    if model_name == "Dense_NoPool_NoDrop_NoBN":
        return StandardizedModelWrapper(
            BhandariCNN(k_lags=k_lags, u_users=u_users, use_pool=False, use_drop=False, use_bn=False, use_tanh=False)
        )
    if model_name == "Dense_Tanh_Only":
        return StandardizedModelWrapper(
            BhandariCNN(k_lags=k_lags, u_users=u_users, use_pool=False, use_drop=False, use_bn=False, use_tanh=True)
        )
    if model_name in ("Pure_Conv", "Pure_Conv_3Restarts"):
        return StandardizedModelWrapper(
            PureConvNet(k_lags=k_lags, u_users=u_users, kernel_size=3, add_only_pool=False)
        )
    if model_name == "Add_Only_Pool":
        return StandardizedModelWrapper(
            PureConvNet(k_lags=k_lags, u_users=u_users, kernel_size=3, add_only_pool=True)
        )
    if model_name == "Conv1x1_Head":
        return StandardizedModelWrapper(
            PureConvNet(k_lags=k_lags, u_users=u_users, kernel_size=1, add_only_pool=False)
        )
    if model_name == "Shared_Lin":
        return StandardizedModelWrapper(
            WhitenedSharedLinearNet(k_lags=k_lags), is_whitened_linear=True
        )
    if model_name == "Shared_MLP":
        return StandardizedModelWrapper(SharedMLPNet(k_lags=k_lags, hidden_dim=32))
    if model_name in ("Res_Global", "Res_Global_ShufTr"):
        return StandardizedModelWrapper(
            ResidualConvGlobalNet(k_lags=k_lags, hidden_ch=16), takes_raw_skip=True
        )
    if model_name == "Res_WinMean":
        return StandardizedModelWrapper(
            ResidualWinMeanNet(k_lags=k_lags, hidden_dim=32), takes_raw_skip=True
        )
    if model_name == "Res_PerUser":
        return StandardizedModelWrapper(
            ResidualPerUserNet(k_lags=k_lags, u_users=u_users, hidden_dim=32), takes_raw_skip=True
        )
    raise ValueError(f"Unknown model_name: {model_name}")


# =============================================================================
# Training, Restart Validation Selection, LR Search & Dead-ReLU Forensics
# =============================================================================

def train_single_run(
    model_name: str,
    ds: Dict[str, np.ndarray],
    lr: float,
    torch_seed: int,
    steps: int = DEFAULT_STEPS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    val_interval: int = VAL_INTERVAL,
) -> Tuple[StandardizedModelWrapper, float]:
    """
    Train one model restart with training-set standardization/whitening, Adam + CosineAnnealingLR,
    validation every `val_interval` steps, early stopping after cosine cooldown, and
    best-validation checkpoint restoration.
    """
    torch.manual_seed(torch_seed)
    rng = np.random.default_rng(torch_seed)

    k_lags = ds["X_train"].shape[1]
    u_users = ds["X_train"].shape[2]
    model = build_model(model_name, k_lags=k_lags, u_users=u_users)
    model.fit_input_stats(ds["X_train"])

    x_tr = torch.from_numpy(ds["X_train"])
    y_tr = torch.from_numpy(ds["Y_train"])
    x_va = torch.from_numpy(ds["X_val"])
    y_va = torch.from_numpy(ds["Y_val"])

    n_tr = x_tr.shape[0]
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(steps, 1), eta_min=lr * 1e-4
    )
    loss_fn = nn.MSELoss()

    shuffle_users = model_name == "Res_Global_ShufTr"

    best_val_mse = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    checks_without_improve = 0
    min_warmup_steps = int(0.75 * steps)

    model.train()
    for step in range(1, steps + 1):
        idx = rng.integers(0, n_tr, size=batch_size)
        xb = x_tr[idx]
        yb = y_tr[idx]

        if shuffle_users:
            perm = torch.from_numpy(rng.permutation(u_users)).long()
            xb = xb[:, :, perm, :]
            yb = yb[:, perm, :]

        optimizer.zero_grad()
        pred = model(xb)
        loss = loss_fn(pred, yb)
        loss.backward()
        optimizer.step()
        scheduler.step()

        if step % val_interval == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                val_pred = model(x_va)
                val_mse = float(loss_fn(val_pred, y_va).item())
            if math.isfinite(val_mse) and val_mse < best_val_mse * (1.0 - 1e-5):
                best_val_mse = val_mse
                best_state = copy.deepcopy(model.state_dict())
                checks_without_improve = 0
            else:
                if math.isfinite(val_mse) and val_mse < best_val_mse:
                    best_val_mse = val_mse
                    best_state = copy.deepcopy(model.state_dict())
                checks_without_improve += 1

            model.train()
            if step >= min_warmup_steps and checks_without_improve >= EARLY_STOP_PATIENCE_CHECKS:
                break

    model.load_state_dict(best_state)
    model.eval()
    return model, best_val_mse


def _train_seed_restarts(
    model_name: str,
    ds: Dict[str, np.ndarray],
    lr: float,
    s_idx: int,
    steps: int,
    batch_size: int,
    n_restarts: int = DEFAULT_RESTARTS,
) -> Tuple[StandardizedModelWrapper, float, int, List[float]]:
    """
    Train `n_restarts` independent initializations for seed `s_idx` at `lr`,
    returning the model with the lowest VALIDATION error (never touching test).
    """
    best_model: Optional[StandardizedModelWrapper] = None
    best_val = float("inf")
    best_r = 0
    val_norm_list: List[float] = []

    for r in range(n_restarts):
        m_cand, val_cand = train_single_run(
            model_name=model_name,
            ds=ds,
            lr=lr,
            torch_seed=70_000 + s_idx * 100 + r,
            steps=steps,
            batch_size=batch_size,
        )
        val_norm_list.append(val_cand / SIG2)
        if val_cand < best_val or best_model is None:
            best_val = val_cand
            best_model = m_cand
            best_r = r

    assert best_model is not None
    return best_model, best_val, best_r, val_norm_list


def select_best_lr(
    model_name: str,
    datasets_seeds_0_to_2: List[Dict[str, np.ndarray]],
    steps: int = DEFAULT_STEPS,
    n_restarts: int = DEFAULT_RESTARTS,
    fixed_lr: Optional[float] = None,
) -> Tuple[float, Dict[str, float], Dict[int, Tuple[StandardizedModelWrapper, float, int, List[float]]]]:
    """
    Select LR from LR_GRID using `n_restarts` restarts per seed on seeds 0..2,
    or skip the LR sweep directly when `fixed_lr` is provided (e.g. --quick uses 3e-3).
    """
    batch_size = 1 if model_name == "Paper_B1_1000steps" else DEFAULT_BATCH_SIZE
    run_steps = min(1000, steps) if model_name == "Paper_B1_1000steps" else steps

    if fixed_lr is not None or model_name == "Paper_B1_1000steps":
        use_lr = 1e-4 if model_name == "Paper_B1_1000steps" else float(fixed_lr)
        cached_0_to_2: Dict[int, Tuple[StandardizedModelWrapper, float, int, List[float]]] = {}
        vals: List[float] = []
        for s_idx, ds in enumerate(datasets_seeds_0_to_2):
            bundle = _train_seed_restarts(
                model_name, ds, use_lr, s_idx, run_steps, batch_size, n_restarts=n_restarts
            )
            cached_0_to_2[s_idx] = bundle
            vals.append(bundle[1] / SIG2)
        return use_lr, {f"{use_lr:g}": float(np.mean(vals))}, cached_0_to_2

    lr_scores: Dict[str, float] = {}
    cached_by_lr: Dict[float, Dict[int, Tuple[StandardizedModelWrapper, float, int, List[float]]]] = {}

    for candidate_lr in LR_GRID:
        vals = []
        cached_by_lr[candidate_lr] = {}
        for s_idx, ds in enumerate(datasets_seeds_0_to_2):
            bundle = _train_seed_restarts(
                model_name, ds, candidate_lr, s_idx, run_steps, batch_size, n_restarts=n_restarts
            )
            cached_by_lr[candidate_lr][s_idx] = bundle
            vals.append(bundle[1] / SIG2)
        lr_scores[f"{candidate_lr:g}"] = float(np.mean(vals))

    best_lr = min(LR_GRID, key=lambda c: lr_scores[f"{c:g}"])
    return best_lr, lr_scores, cached_by_lr[best_lr]


def compute_dead_relu_forensics(
    model: nn.Module,
    x_test_np: np.ndarray,
    y_pred_test: np.ndarray,
) -> Dict[str, Any]:
    """
    Log test_pred_std and per-layer zero-ReLU fractions [L1, L2, L3] for Pure_Conv
    and Add_Only_Pool when norm_mse > 3.0.
    """
    test_pred_std = float(np.std(y_pred_test.astype(np.float64)))
    if not isinstance(model, StandardizedModelWrapper) or not isinstance(model.backbone, PureConvNet):
        return {
            "test_pred_std": test_pred_std,
            "zero_relu_fractions": None,
            "dead_relu_collapse": False,
        }

    model.eval()
    with torch.no_grad():
        x_t = model.normalize(torch.from_numpy(x_test_np))
        _, (a1, a2, a3) = model.backbone.forward_with_acts(x_t)
        z1 = float((a1 == 0.0).float().mean().item())
        z2 = float((a2 == 0.0).float().mean().item())
        z3 = float((a3 == 0.0).float().mean().item())

    is_collapsed = bool(test_pred_std < 1e-6 and z3 > 0.999)
    return {
        "test_pred_std": test_pred_std,
        "zero_relu_fractions": [z1, z2, z3],
        "dead_relu_collapse": is_collapsed,
    }


def evaluate_neural_model_across_seeds(
    model_name: str,
    datasets: List[Dict[str, np.ndarray]],
    steps: int = DEFAULT_STEPS,
    n_restarts: int = DEFAULT_RESTARTS,
    fixed_lr: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Run LR sweep on seeds 0..2 (unless `fixed_lr` is set), then train & evaluate
    `n_restarts` restarts per seed across all provided seeds, selecting strictly by val MSE.
    """
    n_seeds = len(datasets)
    lr_subset = datasets[: min(3, n_seeds)]
    chosen_lr, lr_grid_scores, cached_0_to_2 = select_best_lr(
        model_name, lr_subset, steps=steps, n_restarts=n_restarts, fixed_lr=fixed_lr
    )

    batch_size = 1 if model_name == "Paper_B1_1000steps" else DEFAULT_BATCH_SIZE
    run_steps = min(1000, steps) if model_name == "Paper_B1_1000steps" else steps
    is_per_user = model_name in PER_USER_NEURAL_MODELS

    per_seed_records: List[Dict[str, Any]] = []
    forensics_failures: List[Dict[str, Any]] = []

    for s_idx, ds in enumerate(datasets):
        if s_idx in cached_0_to_2:
            best_model, best_val, best_r, val_restart_list = cached_0_to_2[s_idx]
        else:
            best_model, best_val, best_r, val_restart_list = _train_seed_restarts(
                model_name, ds, chosen_lr, s_idx, run_steps, batch_size, n_restarts=n_restarts
            )

        best_model.eval()
        with torch.no_grad():
            pred_same = best_model(torch.from_numpy(ds["X_test"])).numpy()
            same_metrics = compute_mse_metrics(pred_same, ds["Y_test"])

            if is_per_user:
                shuf_metrics = None
                new_metrics = None
            else:
                pred_shuf_raw = best_model(torch.from_numpy(ds["X_test_shuf"])).numpy()
                pred_shuf_aligned = pred_shuf_raw[:, ds["inv_perm"], :]
                shuf_metrics = compute_mse_metrics(pred_shuf_aligned, ds["Y_test"])

                pred_new = best_model(torch.from_numpy(ds["X_test_new"])).numpy()
                new_metrics = compute_mse_metrics(pred_new, ds["Y_test_new"])

        if model_name in ("Pure_Conv", "Add_Only_Pool", "Shared_CNN") and same_metrics["norm_mse"] > 3.0:
            diag = compute_dead_relu_forensics(best_model, ds["X_test"], pred_same)
            forensics_failures.append(
                {
                    "seed_idx": s_idx,
                    "norm_mse": same_metrics["norm_mse"],
                    **diag,
                }
            )

        per_seed_records.append(
            {
                "seed_idx": s_idx,
                "best_restart": best_r,
                "restart_val_norm_mses": val_restart_list,
                "val_norm_mse": best_val / SIG2,
                "same": same_metrics,
                "shuffled": shuf_metrics,
                "new": new_metrics,
            }
        )

    return {
        "chosen_lr": chosen_lr,
        "n_restarts": n_restarts,
        "lr_grid_val_norm_mse": lr_grid_scores,
        "per_seed": per_seed_records,
        "forensics_failures": forensics_failures,
    }


# =============================================================================
# Section B8: Target-Offset / Causal Alignment Verification (True Per-Seed Pairing)
# =============================================================================

def run_section_b8_target_offset(
    n_seeds: int = 10,
    steps: int = DEFAULT_STEPS,
    n_restarts: int = DEFAULT_RESTARTS,
    fixed_lr: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Verify target-offset sensitivity on AR(1) rho=0.9 (K=1) with true per-seed pairing:
      - offset=0: target is g_clean[t-1] (oracle bound = 0.0000)
      - offset=1: target is g_clean[t]   (oracle bound = 0.1000)
      - offset=2: target is g_clean[t+1] (oracle bound = 0.1900)
    """
    cfg = ChannelConfig(mode="ar1", rho=0.9)
    offsets_out: Dict[str, Any] = {}

    for offset in (0, 1, 2):
        datasets: List[Dict[str, np.ndarray]] = []
        copy_same_per_seed: List[float] = []
        copy_new_per_seed: List[float] = []

        for s in range(n_seeds):
            g_obs_in, g_clean_in, _ = generate_channel(seed=100 + s, cfg=cfg)
            g_obs_new, g_clean_new, _ = generate_channel(seed=300 + s, cfg=cfg)

            def _slice_offset(go: np.ndarray, gc: np.ndarray) -> Dict[str, np.ndarray]:
                def _rng(t_start: int, t_end: int) -> Tuple[np.ndarray, np.ndarray]:
                    end_clamped = min(t_end, D - 1 - (offset - 1))
                    n = end_clamped - t_start + 1
                    x = np.empty((n, 1, U, 2), dtype=np.float32)
                    y = np.empty((n, U, 2), dtype=np.float32)
                    for i, t_ref in enumerate(range(t_start, end_clamped + 1)):
                        x[i, 0] = go[t_ref - 1]
                        y[i] = gc[t_ref - 1 + offset]
                    return x, y

                x_tr, y_tr = _rng(1, TRAIN_END_TARGET)
                x_va, y_va = _rng(TRAIN_END_TARGET + 1, VAL_END_TARGET)
                x_te, y_te = _rng(VAL_END_TARGET + 1, TEST_END_TARGET)
                return {
                    "X_train": x_tr, "Y_train": y_tr,
                    "X_val": x_va, "Y_val": y_va,
                    "X_test": x_te, "Y_test": y_te,
                }

            sp_in = _slice_offset(g_obs_in, g_clean_in)
            sp_new = _slice_offset(g_obs_new, g_clean_new)
            x_shuf, perm, inv_perm = permute_users_test(sp_in["X_test"], perm_seed=10_000 + s)

            copy_same_per_seed.append(
                compute_mse_metrics(sp_in["X_test"][:, 0], sp_in["Y_test"])["norm_mse"]
            )
            copy_new_per_seed.append(
                compute_mse_metrics(sp_new["X_test"][:, 0], sp_new["Y_test"])["norm_mse"]
            )

            datasets.append(
                {
                    **sp_in,
                    "X_test_shuf": x_shuf,
                    "perm": perm,
                    "inv_perm": inv_perm,
                    "X_test_new": sp_new["X_test"],
                    "Y_test_new": sp_new["Y_test"],
                }
            )

        oracle_norm = 0.0 if offset == 0 else (1.0 - (0.9 ** offset))
        offsets_out[f"offset_{offset}"] = {
            "oracle_bound": {
                "label": "oracle bound, not a method",
                "norm_mse": oracle_norm,
                "mse": oracle_norm * SIG2,
            },
            "Copy_Prev_per_seed_norm_mse": {
                "same": copy_same_per_seed,
                "new": copy_new_per_seed,
            },
            "Shared_Lin": evaluate_neural_model_across_seeds(
                "Shared_Lin", datasets, steps=steps, n_restarts=n_restarts, fixed_lr=fixed_lr
            ),
            "Paper_CNN": evaluate_neural_model_across_seeds(
                "Paper_CNN", datasets, steps=steps, n_restarts=n_restarts, fixed_lr=fixed_lr
            ),
        }

    return offsets_out


# =============================================================================
# Full 8-Section Benchmark Orchestrator (With --quick, --only-b7 & --resume)
# =============================================================================

def _run_condition(
    cond_id: str,
    cfg: ChannelConfig,
    k_lags: int,
    neural_models: Sequence[str],
    n_seeds: int = 10,
    steps: int = DEFAULT_STEPS,
    n_restarts: int = DEFAULT_RESTARTS,
    fixed_lr: Optional[float] = None,
    bound_block: Optional[Dict[str, object]] = None,
) -> Dict[str, Any]:
    """Run all 14 baselines + specified neural models over `n_seeds` paired seeds."""
    t0 = time.perf_counter()
    datasets = [build_paired_seed_dataset(s=s, cfg=cfg, k_lags=k_lags) for s in range(n_seeds)]

    baseline_per_seed: Dict[str, List[Dict[str, Any]]] = {b: [] for b in ALL_BASELINES}
    for s in range(n_seeds):
        res_s = evaluate_all_baselines_for_seed(s=s, cfg=cfg, k_lags=k_lags)
        for b in ALL_BASELINES:
            baseline_per_seed[b].append({"seed_idx": s, **res_s[b]})

    neural_out: Dict[str, Any] = {}
    for m_name in neural_models:
        neural_out[m_name] = evaluate_neural_model_across_seeds(
            m_name, datasets, steps=steps, n_restarts=n_restarts, fixed_lr=fixed_lr
        )

    elapsed = time.perf_counter() - t0
    block: Dict[str, Any] = {
        "condition_id": cond_id,
        "config": {
            "mode": cfg.mode,
            "rho": cfg.rho,
            "snr_db": "inf" if math.isinf(cfg.snr_db) else cfg.snr_db,
            "fd_max": cfg.fd_max,
            "fd_jakes": cfg.fd_jakes,
            "k_lags": k_lags,
            "n_seeds": n_seeds,
        },
        "elapsed_sec": round(elapsed, 2),
        "baselines": baseline_per_seed,
        "neural": neural_out,
    }
    if bound_block is not None:
        block["oracle_bound"] = bound_block
    return block


def refresh_baselines_in_existing_results(results: Dict[str, Any]) -> None:
    """Recompute closed-form baselines (including Derot_Phase_K) across all saved conditions."""
    for sec_name, sec_dict in results.get("sections", {}).items():
        if sec_name == "B8":
            continue
        for cid, c_block in sec_dict.items():
            cfg_d = c_block["config"]
            snr_raw = cfg_d.get("snr_db", "inf")
            snr_val = float("inf") if snr_raw == "inf" else float(snr_raw)
            cfg = ChannelConfig(
                mode=cfg_d["mode"],
                rho=float(cfg_d["rho"]),
                snr_db=snr_val,
                fd_max=float(cfg_d["fd_max"]),
                fd_jakes=float(cfg_d["fd_jakes"]),
            )
            k_lags = int(cfg_d["k_lags"])
            n_seeds = int(cfg_d["n_seeds"])
            base_per_seed: Dict[str, List[Dict[str, Any]]] = {b: [] for b in ALL_BASELINES}
            for s in range(n_seeds):
                res_s = evaluate_all_baselines_for_seed(s=s, cfg=cfg, k_lags=k_lags)
                for b in ALL_BASELINES:
                    base_per_seed[b].append({"seed_idx": s, **res_s[b]})
            c_block["baselines"] = base_per_seed


def run_full_benchmark(
    output_path: str = "results/benchmark_results.json",
    n_seeds: int = 10,
    steps: int = DEFAULT_STEPS,
    n_restarts: int = DEFAULT_RESTARTS,
    resume: bool = False,
    quick: bool = False,
    only_b7: bool = False,
) -> Dict[str, Any]:
    """
    Execute all 8 benchmark sections (Main, B2..B8), or:
      - `quick=True`: 1 LR (3e-3), 1 restart, 3 seeds, 500 steps, Main + B7 only.
      - `only_b7=True`: refresh baselines across all saved sections and re-run B7 only.
    """
    t_wall_start = time.perf_counter()
    torch.set_num_threads(1)

    fixed_lr: Optional[float] = None
    if quick:
        n_seeds = 3
        steps = 500
        n_restarts = 1
        fixed_lr = QUICK_LR

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    if (resume or only_b7) and out_file.exists():
        results: Dict[str, Any] = json.loads(out_file.read_text(encoding="utf-8"))
        results.setdefault("sections", {})
        print(f"Loaded existing checkpoint: {out_file}")
    else:
        results = {
            "metadata": {
                "U": U,
                "D": D,
                "SIG2": SIG2,
                "n_seeds": n_seeds,
                "steps": steps,
                "n_restarts": n_restarts,
                "batch_size": DEFAULT_BATCH_SIZE,
                "val_interval": VAL_INTERVAL,
                "lr_grid": [fixed_lr] if fixed_lr is not None else list(LR_GRID),
                "quick_mode": quick,
                "torch_num_threads": 1,
                "total_elapsed_sec": 0.0,
                "wall_elapsed_sec": 0.0,
            },
            "sections": {},
        }

    def _save() -> None:
        total_s = 0.0
        for sec_k, sec_v in results["sections"].items():
            if sec_k == "B8":
                total_s += float(sec_v.get("elapsed_sec", 0.0))
            else:
                for cond_v in sec_v.values():
                    total_s += float(cond_v.get("elapsed_sec", 0.0))
        results["metadata"]["total_elapsed_sec"] = round(total_s, 2)
        results["metadata"]["wall_elapsed_sec"] = round(time.perf_counter() - t_wall_start, 2)
        with out_file.open("w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

    def _has_cond(sec: str, cid: str) -> bool:
        return resume and cid in results["sections"].get(sec, {})

    if only_b7:
        print("[B7-Only] Refreshing closed-form baselines (including Derot_Phase_K) across saved sections ...")
        refresh_baselines_in_existing_results(results)
        _save()
    else:
        # 1. Section Main: K=1, rho in {0.9, 0.5, 0.25, 0.0}
        main_models = [
            "Paper_B1_1000steps",
            "Paper_CNN",
            "Paper_CNN_Skip",
            "Paper_CNN_SlotHead_Old",
            "Shared_CNN",
            "Pure_Conv",
            "Shared_Lin",
            "Shared_MLP",
            "Res_Global",
            "Res_Global_ShufTr",
            "Res_WinMean",
            "Res_PerUser",
        ]
        results["sections"].setdefault("Main", {})
        for rho in (0.9, 0.5, 0.25, 0.0):
            cid = f"ar1_rho_{rho}"
            if _has_cond("Main", cid):
                print(f"[Main] Skipping {cid} (already saved)")
                continue
            print(f"[Main] Running {cid} ...")
            results["sections"]["Main"][cid] = _run_condition(
                cid, ChannelConfig(mode="ar1", rho=rho), k_lags=1,
                neural_models=main_models, n_seeds=n_seeds, steps=steps,
                n_restarts=n_restarts, fixed_lr=fixed_lr,
                bound_block=oracle_ar1_bound(rho, mode="ar1"),
            )
            _save()

        if not quick:
            # 2. Section B2: Single-factor ablations, rho in {0.9, 0.25}
            b2_models = [
                "Paper_CNN",
                "No_Pool",
                "No_Drop",
                "No_BN",
                "With_Tanh",
                "Pure_Conv",
                "Add_Only_Pool",
            ]
            results["sections"].setdefault("B2", {})
            for rho in (0.9, 0.25):
                cid = f"ablation_rho_{rho}"
                if _has_cond("B2", cid):
                    print(f"[B2] Skipping {cid} (already saved)")
                    continue
                print(f"[B2] Running {cid} ...")
                results["sections"]["B2"][cid] = _run_condition(
                    cid, ChannelConfig(mode="ar1", rho=rho), k_lags=1,
                    neural_models=b2_models, n_seeds=n_seeds, steps=steps,
                    n_restarts=n_restarts, fixed_lr=fixed_lr,
                    bound_block=oracle_ar1_bound(rho, mode="ar1"),
                )
                _save()

            # 3. Section B3: Dense-head tests, rho=0.9
            b3_models = [
                "Paper_CNN",
                "Dense_NoPool_NoDrop_NoBN",
                "Dense_Tanh_Only",
                "Shared_CNN",
                "Pure_Conv",
                "Conv1x1_Head",
                "Shared_Lin",
            ]
            results["sections"].setdefault("B3", {})
            if _has_cond("B3", "dense_head_rho_0.9"):
                print("[B3] Skipping dense_head_rho_0.9 (already saved)")
            else:
                print("[B3] Running dense_head_rho_0.9 ...")
                results["sections"]["B3"]["dense_head_rho_0.9"] = _run_condition(
                    "dense_head_rho_0.9", ChannelConfig(mode="ar1", rho=0.9), k_lags=1,
                    neural_models=b3_models, n_seeds=n_seeds, steps=steps,
                    n_restarts=n_restarts, fixed_lr=fixed_lr,
                    bound_block=oracle_ar1_bound(0.9, mode="ar1"),
                )
                _save()

            # 4. Section B4: Random LoS amplitude artifact test, rho in {0.5, 0.25}
            b4_models = ["Paper_CNN", "Shared_CNN", "Pure_Conv", "Shared_Lin", "Shared_MLP", "Res_Global", "Res_WinMean"]
            results["sections"].setdefault("B4", {})
            for rho in (0.5, 0.25):
                cid = f"rand_los_rho_{rho}"
                if _has_cond("B4", cid):
                    print(f"[B4] Skipping {cid} (already saved)")
                    continue
                print(f"[B4] Running {cid} ...")
                results["sections"]["B4"][cid] = _run_condition(
                    cid, ChannelConfig(mode="rand_los", rho=rho), k_lags=1,
                    neural_models=b4_models, n_seeds=n_seeds, steps=steps,
                    n_restarts=n_restarts, fixed_lr=fixed_lr,
                    bound_block=oracle_ar1_bound(rho, mode="rand_los"),
                )
                _save()

            # 5. Section B5: Multi-frame sweep, K in {1, 4, 8}, rho=0.5
            b5_models = ["Paper_CNN", "Shared_CNN", "Pure_Conv", "Shared_Lin", "Shared_MLP", "Res_Global", "Res_WinMean", "Res_PerUser"]
            results["sections"].setdefault("B5", {})
            for k_lags in (1, 4, 8):
                cid = f"multiframe_K_{k_lags}_rho_0.5"
                if _has_cond("B5", cid):
                    print(f"[B5] Skipping {cid} (already saved)")
                    continue
                print(f"[B5] Running {cid} ...")
                results["sections"]["B5"][cid] = _run_condition(
                    cid, ChannelConfig(mode="ar1", rho=0.5), k_lags=k_lags,
                    neural_models=b5_models, n_seeds=n_seeds, steps=steps,
                    n_restarts=n_restarts, fixed_lr=fixed_lr,
                    bound_block=oracle_ar1_bound(0.5, mode="ar1"),
                )
                _save()

            # 6. Section B6: Noisy CSI SNR sweep, K=4, rho=0.9, steady-state Kalman bound
            b6_models = ["Paper_CNN", "Shared_CNN", "Pure_Conv", "Shared_Lin", "Shared_MLP", "Res_Global", "Res_WinMean", "Res_PerUser"]
            results["sections"].setdefault("B6", {})
            for snr_db in (float("inf"), 20.0, 10.0, 0.0):
                snr_tag = "inf" if math.isinf(snr_db) else f"{int(snr_db)}dB"
                cid = f"snr_{snr_tag}_K_4_rho_0.9"
                if _has_cond("B6", cid):
                    print(f"[B6] Skipping {cid} (already saved)")
                    continue
                print(f"[B6] Running {cid} ...")
                results["sections"]["B6"][cid] = _run_condition(
                    cid, ChannelConfig(mode="ar1", rho=0.9, snr_db=snr_db), k_lags=4,
                    neural_models=b6_models, n_seeds=n_seeds, steps=steps,
                    n_restarts=n_restarts, fixed_lr=fixed_lr,
                    bound_block=steady_state_kalman_ar1_bound(0.9, snr_db),
                )
                _save()

    # 7. Section B7: Doppler LoS rotation & 16-oscillator Jakes fading, K=4 (with regime floors)
    b7_models = ["Paper_CNN", "Paper_CNN_Skip", "Shared_CNN", "Pure_Conv", "Shared_Lin", "Shared_MLP", "Res_Global", "Res_WinMean", "Res_PerUser"]
    results["sections"].setdefault("B7", {})
    if _has_cond("B7", "doppler_K_4") and not only_b7:
        print("[B7] Skipping doppler_K_4 (already saved)")
    else:
        print("[B7] Running doppler_K_4 ...")
        results["sections"]["B7"]["doppler_K_4"] = _run_condition(
            "doppler_K_4", ChannelConfig(mode="doppler", rho=0.9, fd_max=0.05), k_lags=4,
            neural_models=b7_models, n_seeds=n_seeds, steps=steps,
            n_restarts=n_restarts, fixed_lr=fixed_lr,
            bound_block=regime_floor_bound("doppler", rho=0.9),
        )
        _save()

    if _has_cond("B7", "jakes_K_4") and not only_b7:
        print("[B7] Skipping jakes_K_4 (already saved)")
    else:
        print("[B7] Running jakes_K_4 ...")
        results["sections"]["B7"]["jakes_K_4"] = _run_condition(
            "jakes_K_4", ChannelConfig(mode="jakes", fd_jakes=0.1), k_lags=4,
            neural_models=b7_models, n_seeds=n_seeds, steps=steps,
            n_restarts=n_restarts, fixed_lr=fixed_lr,
            bound_block=regime_floor_bound("jakes"),
        )
        _save()

    if not quick and not only_b7:
        # 8. Section B8: Target-offset check
        b8_done = resume and all(
            k in results["sections"].get("B8", {}) for k in ("offset_0", "offset_1", "offset_2")
        )
        if b8_done:
            print("[B8] Skipping target_offset_check (already saved)")
        else:
            print("[B8] Running target_offset_check ...")
            t_b8 = time.perf_counter()
            b8_res = run_section_b8_target_offset(
                n_seeds=n_seeds, steps=steps, n_restarts=n_restarts, fixed_lr=fixed_lr
            )
            b8_res["elapsed_sec"] = round(time.perf_counter() - t_b8, 2)
            results["sections"]["B8"] = b8_res
            _save()

    wall_s = round(time.perf_counter() - t_wall_start, 2)
    results["metadata"]["wall_elapsed_sec"] = wall_s
    _save()
    print(f"BENCHMARK COMPLETE. Saved to {out_file} | wall_elapsed_sec={wall_s:.2f}s ({wall_s/60.0:.2f} min)")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run LEO CSI Neural vs Closed-Form Benchmark")
    parser.add_argument("--out", type=str, default="results/benchmark_results.json")
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--restarts", type=int, default=DEFAULT_RESTARTS)
    parser.add_argument("--resume", action="store_true", help="Skip already-completed conditions in --out")
    parser.add_argument("--quick", action="store_true", help="Fast mode: 1 LR (3e-3), 1 restart, 3 seeds, 500 steps, Main + B7 only")
    parser.add_argument("--only-b7", action="store_true", help="Refresh baselines across saved sections and re-run B7 only")
    args = parser.parse_args()
    run_full_benchmark(
        output_path=args.out,
        n_seeds=args.seeds,
        steps=args.steps,
        n_restarts=args.restarts,
        resume=args.resume,
        quick=args.quick,
        only_b7=args.only_b7,
    )