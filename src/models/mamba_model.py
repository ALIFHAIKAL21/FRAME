"""
Micro-BiMamba4TS: Fast Hardware-Optimized Bidirectional Selective State Space Model for Time-Series
Dedicated Momentum Inertia & Exhaustion Spotter for XAU/USD M30.
Pure PyTorch implementation running natively on CUDA and CPU with zero C++ compilation dependencies.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class FastSelectiveSSM(nn.Module):
    """
    Fast Vectorized Selective State Space (S6) Layer in Pure PyTorch.
    Computes continuous dynamical state space:
      h'(t) = A h(t) + B x(t)
      y(t)  = C h(t) + D x(t)
    with input-dependent dynamic parameters Delta, B, C.
    """
    def __init__(self, d_model: int = 128, d_state: int = 16, conv_kernel: int = 4):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state

        # Input projection into signal and gate branches
        self.proj_in = nn.Linear(d_model, d_model * 2, bias=False)

        # 1D Depthwise Causal Convolution for local context
        self.conv1d = nn.Conv1d(
            in_channels=d_model,
            out_channels=d_model,
            kernel_size=conv_kernel,
            padding=conv_kernel - 1,
            groups=d_model,
            bias=True
        )

        # Selective Parameter Projections (Dynamic Delta, B, C)
        self.dt_proj = nn.Linear(d_model, d_model, bias=True)
        self.B_proj = nn.Linear(d_model, d_state, bias=False)
        self.C_proj = nn.Linear(d_model, d_state, bias=False)

        # Log-spaced continuous A initialization (HiPPO prior)
        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(d_model, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(d_model))

        # Output projection
        self.proj_out = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (Batch, Seq_Len, d_model)
        B, L, D = x.shape

        # Branching: signal u and multiplicative gate z
        u, z = self.proj_in(x).chunk(2, dim=-1)

        # Causal depthwise 1D conv
        u_conv = self.conv1d(u.transpose(1, 2))[:, :, :L].transpose(1, 2)
        u_act = F.silu(u_conv)

        # Compute dynamic selective SSM parameters
        dt = F.softplus(self.dt_proj(u_act)) # (B, L, D)
        B_mat = self.B_proj(u_act)          # (B, L, N)
        C_mat = self.C_proj(u_act)          # (B, L, N)
        A = -torch.exp(self.A_log)          # (D, N)

        # Recurrent state dynamics
        h = torch.zeros(B, D, self.d_state, device=x.device, dtype=x.dtype)
        y_list = []

        for t in range(L):
            dt_t = dt[:, t, :, None] # (B, D, 1)
            dA = torch.exp(A[None, :, :] * dt_t) # (B, D, N)
            dB = dt_t * B_mat[:, t, None, :]     # (B, D, N)
            u_t = u_act[:, t, :, None]           # (B, D, 1)

            h = h * dA + dB * u_t # Recurrence update: (B, D, N)
            y_t = (h * C_mat[:, t, None, :]).sum(dim=-1) + (self.D[None, :] * u_act[:, t, :])
            y_list.append(y_t)

        y = torch.stack(y_list, dim=1) # (B, L, D)
        # Multiplicative gating
        y_gated = y * F.silu(z)
        return self.proj_out(y_gated)


class MicroBiMamba4TS(nn.Module):
    """
    Bidirectional Micro-Mamba for Time-Series (15 Channel M30 Gold).
    Lightweight, fast, and parameter-efficient (~500K params).
    """
    def __init__(
        self,
        in_channels: int = 15,
        d_model: int = 128,
        d_state: int = 16,
        n_layers: int = 2,
        conv_kernel: int = 4,
        dropout: float = 0.15,
        num_classes: int = 1
    ):
        super().__init__()
        self.in_channels = in_channels
        self.d_model = d_model
        self.num_classes = num_classes

        # Channel projection: (15 features -> d_model)
        self.proj_in = nn.Sequential(
            nn.Linear(in_channels, d_model),
            nn.LayerNorm(d_model)
        )

        # Forward & Backward Mamba layers
        self.fwd_layers = nn.ModuleList([
            FastSelectiveSSM(d_model, d_state, conv_kernel) for _ in range(n_layers)
        ])
        self.bwd_layers = nn.ModuleList([
            FastSelectiveSSM(d_model, d_state, conv_kernel) for _ in range(n_layers)
        ])
        self.norms_fwd = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_layers)])
        self.norms_bwd = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_layers)])
        self.dropout = nn.Dropout(dropout)

        # Classification Head: Predicts Local Retracement / Exhaustion Trap Probability
        self.classifier = nn.Sequential(
            nn.Linear(d_model * 2, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Input x: (Batch, in_channels, seq_len) e.g. (B, 15, 64)
        Output: raw logit (Batch,)
        """
        # (B, C, L) -> (B, L, C)
        x_seq = x.permute(0, 2, 1)
        h = self.proj_in(x_seq)

        # Forward scan
        h_fwd = h
        for layer, norm in zip(self.fwd_layers, self.norms_fwd):
            h_fwd = norm(h_fwd + self.dropout(layer(h_fwd)))
        state_fwd = h_fwd[:, -1, :] # final bar state

        # Backward scan (reversed time)
        h_bwd = torch.flip(h, dims=[1])
        for layer, norm in zip(self.bwd_layers, self.norms_bwd):
            h_bwd = norm(h_bwd + self.dropout(layer(h_bwd)))
        state_bwd = h_bwd[:, -1, :] # final bar state

        # Combined bidirectional state
        combined = torch.cat([state_fwd, state_bwd], dim=-1)
        logit = self.classifier(combined)
        if self.num_classes == 1:
            logit = logit.squeeze(-1)
        return logit
