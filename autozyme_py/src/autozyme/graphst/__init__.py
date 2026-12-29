"""AutoZyme Direct-to-Patch module for `graphst` (https://github.com/JinmiaoChenLab/GraphST).
Lifted from autozyme task test_graphst (GraphST 1.1.1).

Modes
-----
1. **Default mode (exact conservative, `approx=False`)**:
   Algorithmically faithful to upstream ``GraphST.train()`` on CPU for the
   default 10X Visium workflow (full ``epochs``, full reconstruction +
   contrastive BCE loss with caller's ``alpha``, ``beta``, ``learning_rate``,
   ``weight_decay``, ``dim_output``, and exact upstream RNG draw order).
   Accelerates training without approximation by:
   - Associative graph propagation ``U = A @ (A @ (X @ W1))`` and analytic
     FP32 gradients that never materialize the dense ``N x P`` reconstruction
     during training.
   - Sparse int32 CSR adjacency ``A`` and row-normalized readout mask ``M`` SpMM.
   - Contiguous fused parameter buffers (``W_cat = [W1, W2^T]`` when ``P >= N``,
     or ``W_row = [W1^T; W2]`` with exact algebraic ``S2 = (A @ X)^T @ (A @ X)``
     Gram factoring in FP32 when ``A`` is symmetric and ``P < N``) and vertical
     ``2N`` batched contrastive GEMMs.
   - Fused FP32 Adam (``torch._fused_adam_`` when available, in-place fallback
     otherwise), skipping the unused lazy ``torch.optim.Adam`` import.

2. **Explicit opt-in fast approximate mode (`approx=True`, OFF by default)**:
   Activated ONLY when the caller explicitly opts in via
   ``autozyme.graphst.set_approx_mode(True)``, the context manager
   ``with autozyme.graphst.approx_mode(): ...``, or environment variable
   ``AUTOZYME_GRAPHST_APPROX=1``.
   Projects features onto a rank-32 Nystrom randomized SVD subspace, omits the
   contrastive term, and runs a 48-step cosine-strided FP32 reconstruction
   schedule for exploratory use. Automatically warns and falls back to exact
   conservative training when ``epochs != 600``, ``learning_rate`` is outside
   ``[1e-3, 1e-2]``, ``alpha <= 0``, ``deconvolution=True``, dimensions are
   small (``N < 64``, ``P < 64``, ``D < 32``), or the input fails the heuristic
   spectral guard (rank-32 uncentered energy ``< 0.50`` or ``>= 80%`` of
   nonzero genes with ``std in [0.90, 1.10]``).

   **Important limitation**: Because approximate mode restricts training to a
   32-dimensional randomized subspace (seeded from 40 random spots or genes),
   it can severely attenuate or erase marker contrast across tissue regions of
   **any** size (including large clusters of 100-400+ spots, losing up to ~85%
   of marker contrast on human Visium tissues, varying with ``random_seed``),
   reduce median within-gene spatial standard deviation by ~25%-65% (with the
   lowest 10% of genes losing >85%-95%), and alter spatial clustering. Entering
   approximate mode emits a runtime ``UserWarning``; use it only for coarse
   exploratory prototyping and always validate biological findings with default
   conservative training.

Scope and fallbacks
-------------------
Accelerates CPU ``datatype == "10X"`` (the GraphST default) with finite
float32 features, standard ``label_CSL`` (``[1, 0]`` per spot), positive
``epochs``, and the stock ``GraphST.model.Encoder`` class bound at activation
(edited ``Encoder.forward`` methods or local forks are unsupported). Non-CPU
devices (CUDA/MPS), ``datatype`` in ``{"Stereo", "Slide"}``, non-standard
labels, non-finite inputs, zero-degree readout rows,
``AUTOZYME_DISABLE_NATIVE=1``, and ``autozyme.disabled()`` blocks delegate
cleanly to upstream ``GraphST.train``.
"""
from __future__ import annotations

import contextlib
import contextvars
import math
import os
from pathlib import Path
import warnings
from typing import Any

from autozyme._core import register_patch

_ORIG_TRAIN: Any = None
_ORIG_ENCODER: Any = None

# Explicit opt-in switch for the fast approximate rSVD/48-epoch mode.
# _GLOBAL_APPROX_MODE is process-wide (inherited by worker threads);
# _APPROX_MODE_OVERRIDE scopes `with approx_mode():` to the active context.
_GLOBAL_APPROX_MODE: bool | None = None
_APPROX_MODE_OVERRIDE: contextvars.ContextVar[bool | None] = contextvars.ContextVar(
    "autozyme_graphst_approx_override", default=None
)


def _native_disabled() -> bool:
    return os.environ.get("AUTOZYME_DISABLE_NATIVE", "").strip().lower() in (
        "1", "true", "yes", "on",
    )


def _env_approx_enabled() -> bool:
    return os.environ.get("AUTOZYME_GRAPHST_APPROX", "").strip().lower() in (
        "1", "true", "yes", "on",
    )


def set_approx_mode(enabled: bool = True) -> None:
    """Explicitly opt into (or out of) GraphST's fast approximate rSVD solver process-wide.

    Warning: approximate mode restricts training to a rank-32 subspace and can
    severely attenuate marker contrast even on large clusters (100-400+ spots,
    up to ~85% loss) and reduce median within-gene spatial variation by
    ~25%-65%. Use only for coarse exploratory prototyping.

    Also updates any active ``approx_mode()`` context override in the calling
    thread so an inner ``set_approx_mode(False)`` takes effect immediately.
    """
    global _GLOBAL_APPROX_MODE
    val = bool(enabled)
    _GLOBAL_APPROX_MODE = val
    if _APPROX_MODE_OVERRIDE.get() is not None:
        _APPROX_MODE_OVERRIDE.set(val)


def get_approx_mode() -> bool:
    """Return True iff the opt-in fast approximate mode is enabled (default False)."""
    ov = _APPROX_MODE_OVERRIDE.get()
    if ov is not None:
        return ov
    if _GLOBAL_APPROX_MODE is not None:
        return _GLOBAL_APPROX_MODE
    return _env_approx_enabled()


@contextlib.contextmanager
def approx_mode(enabled: bool = True):
    """Context manager to temporarily opt into (or out of) fast approximate mode.

    Scoped to the calling thread/context only. Warning: rank-32 approximate
    training can severely attenuate marker contrast on regions of any size
    (including 100-400+ spot clusters) and reduce within-gene spatial
    variation by ~25%-65%. Validate with default conservative training.
    """
    token = _APPROX_MODE_OVERRIDE.set(bool(enabled))
    try:
        yield
    finally:
        _APPROX_MODE_OVERRIDE.reset(token)


def _prepare() -> bool:
    """Capture upstream GraphST.train and Encoder before binding."""
    global _ORIG_TRAIN, _ORIG_ENCODER
    import GraphST.GraphST as _gst_mod
    from GraphST.model import Encoder as _enc_cls

    orig = _gst_mod.GraphST.train
    if _ORIG_TRAIN is None and orig is not _fast_train:
        _ORIG_TRAIN = orig
    if _ORIG_ENCODER is None:
        _ORIG_ENCODER = _enc_cls
    return True


def _dense_to_csr_i32(torch, mat, n_rows: int):
    """Convert a dense square tensor to int32 CSR and its transpose."""
    ra, ca = torch.nonzero(mat, as_tuple=True)
    va = mat[ra, ca]
    sym = bool(torch.equal(va, mat[ca, ra]))
    crow = torch.zeros(n_rows + 1, dtype=torch.int32)
    crow[1:] = torch.bincount(ra, minlength=n_rows).cumsum(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        csr = torch.sparse_csr_tensor(crow, ca.int(), va, size=(n_rows, n_rows))
        if sym:
            return csr, csr, True
        order = torch.argsort(ca, stable=True)
        ra_t = ca[order]
        ca_t = ra[order]
        va_t = va[order]
        crow_t = torch.zeros(n_rows + 1, dtype=torch.int32)
        crow_t[1:] = torch.bincount(ra_t, minlength=n_rows).cumsum(0)
        csr_t = torch.sparse_csr_tensor(crow_t, ca_t.int(), va_t, size=(n_rows, n_rows))
    return csr, csr_t, False


def _build_sparse_readout(torch, gn, n_spots: int):
    """Build int32 CSR row-normalized readout M and M^T without dense N x N allocation.

    Returns (M_csr, MT_csr) or (None, None) if any row has zero sum or
    non-finite entries.
    """
    gn_rows, gn_cols = torch.nonzero(gn, as_tuple=True)
    if gn_rows.numel() == 0:
        return None, None
    gn_vals = gn[gn_rows, gn_cols]
    if not bool(torch.isfinite(gn_vals).all()):
        return None, None
    row_sums = torch.zeros(n_spots, dtype=gn.dtype)
    row_sums.index_add_(0, gn_rows, gn_vals)
    if bool((row_sums == 0).any()) or not bool(torch.isfinite(row_sums).all()):
        return None, None
    m_vals = gn_vals / row_sums[gn_rows]

    crow = torch.zeros(n_spots + 1, dtype=torch.int32)
    crow[1:] = torch.bincount(gn_rows, minlength=n_spots).cumsum(0)
    order = torch.argsort(gn_cols, stable=True)
    t_rows = gn_cols[order]
    t_cols = gn_rows[order]
    t_vals = m_vals[order]
    crow_t = torch.zeros(n_spots + 1, dtype=torch.int32)
    crow_t[1:] = torch.bincount(t_rows, minlength=n_spots).cumsum(0)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        m_csr = torch.sparse_csr_tensor(crow, gn_cols.int(), m_vals, size=(n_spots, n_spots))
        mt_csr = torch.sparse_csr_tensor(crow_t, t_cols.int(), t_vals, size=(n_spots, n_spots))
    return m_csr, mt_csr


def _adam_step_inplace(torch, param, grad, m, v, step_size, inv_bc2_sqrt, beta1, beta2, eps, wd, buf):
    if wd != 0.0:
        grad.add_(param, alpha=wd)
    m.mul_(beta1).add_(grad, alpha=1.0 - beta1)
    v.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
    torch.sqrt(v, out=buf)
    buf.mul_(inv_bc2_sqrt).add_(eps)
    param.addcdiv_(m, buf, value=-step_size)


def _svd_subspace(torch, X, k_rank: int, seed: int = 0, oversamp: int = 8):
    """Pure FP32 2-GEMM Nystrom-seeded smaller-side rSVD with Gram eigh."""
    N, P = X.shape
    l_dim = k_rank + min(oversamp, min(N, P) - k_rank)
    if min(N, P) <= int(1.5 * l_dim):
        if N <= P:
            G = torch.mm(X, X.t())
            evals, evecs = torch.linalg.eigh(G)
            evals_k = evals[-k_rank:].flip(0).clamp_min(1e-12)
            U_k = evecs[:, -k_rank:].flip(1)
            S_k = evals_k.sqrt()
            B_k = (U_k * S_k).contiguous()
            V_k = torch.mm(X.t(), U_k / S_k).contiguous()
        else:
            G = torch.mm(X.t(), X)
            evals, evecs = torch.linalg.eigh(G)
            V_k = evecs[:, -k_rank:].flip(1).contiguous()
            B_k = torch.mm(X, V_k).contiguous()
        return B_k, V_k

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed) & 0x7FFFFFFF)
    if P < N:
        idx = torch.randperm(P, generator=gen)[:l_dim]
        Y0 = X.index_select(1, idx)
        Y0.div_(Y0.norm(dim=0, keepdim=True).clamp_min(1e-12))
        Z1 = torch.mm(X.t(), Y0)
        Q_z, _ = torch.linalg.qr(Z1, mode="reduced")
        B_raw = torch.mm(X, Q_z)
        evals, evecs = torch.linalg.eigh(torch.mm(B_raw.t(), B_raw))
        U_k = evecs[:, -k_rank:].flip(1)
        V_k = torch.mm(Q_z, U_k).contiguous()
        B_k = torch.mm(B_raw, U_k).contiguous()
        return B_k, V_k

    idx = torch.randperm(N, generator=gen)[:l_dim]
    Z0t = X.index_select(0, idx).t().contiguous()
    Z0t.div_(Z0t.norm(dim=0, keepdim=True).clamp_min(1e-12))
    Y1 = torch.mm(X, Z0t)
    Q_r, _ = torch.linalg.qr(Y1, mode="reduced")
    C_r = torch.mm(Q_r.t(), X)
    evals, evecs = torch.linalg.eigh(torch.mm(C_r, C_r.t()))
    evals_k = evals[-k_rank:].flip(0).clamp_min(1e-12)
    U_k = evecs[:, -k_rank:].flip(1)
    S_k = evals_k.sqrt()
    B_k = torch.mm(Q_r, U_k * S_k).contiguous()
    V_k = torch.mm(C_r.t(), U_k / S_k).contiguous()
    return B_k, V_k


def _apply_adj_twice(torch, A_dense, B_k):
    """Compute A^2 @ B_k using dense BLAS when A fits in L3 (N^2 <= 2e6), else CSR."""
    N = A_dense.shape[0]
    if N * N <= 2_000_000:
        AB_k = torch.mm(A_dense, B_k)
        return torch.mm(A_dense, AB_k)
    ra, ca = torch.nonzero(A_dense, as_tuple=True)
    va = A_dense[ra, ca]
    crow_a = torch.zeros(N + 1, dtype=torch.int32)
    crow_a[1:] = torch.bincount(ra, minlength=N).cumsum(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        A_csr = torch.sparse_csr_tensor(crow_a, ca.int(), va, size=(N, N))
    AB_k = torch.sparse.mm(A_csr, B_k)
    return torch.sparse.mm(A_csr, AB_k)


def _has_cpu_fused_adam(torch):
    """Some builds expose the operator with only a CUDA kernel."""
    if not callable(getattr(torch, "_fused_adam_", None)):
        return False
    try:
        return torch._C._dispatch_has_kernel_for_dispatch_key("aten::_fused_adam_", "CPU")
    except (AttributeError, RuntimeError, TypeError):
        return False


_APPROX_MIN_UNCENTERED_ENERGY = 0.50
_APPROX_MAX_UNIT_VAR_FRAC = 0.80
_APPROX_LR_MIN = 1e-3
_APPROX_LR_MAX = 1e-2


def _approx_spectral_ok(torch, X, B_k) -> tuple[bool, float, float]:
    """Check whether rank-k subspace B_k = X @ V_k retains enough energy
    and features are not unit-variance scaled (e.g. sc.pp.scale / Pearson residuals)."""
    total_energy = float((X * X).sum().item())
    if total_energy <= 0.0:
        return False, 0.0, 0.0
    cap_energy = float((B_k * B_k).sum().item())
    uncentered_er = cap_energy / total_energy

    # Detect per-gene unit-variance scaling (e.g. sc.pp.scale with or without metadata)
    col_std = X.std(dim=0)
    nz_std = col_std[col_std > 1e-6]
    if nz_std.numel() > 0:
        unit_var_frac = float(((nz_std >= 0.90) & (nz_std <= 1.10)).float().mean().item())
    else:
        unit_var_frac = 0.0

    ok = (
        uncentered_er >= _APPROX_MIN_UNCENTERED_ENERGY
        and unit_var_frac < _APPROX_MAX_UNIT_VAR_FRAC
    )
    return ok, uncentered_er, unit_var_frac


def _train_approx(self, torch, nn, F, X, A_dense, precomputed_svd=None):
    """Explicit opt-in fast approximate rSVD + 48-epoch reconstruction solver."""
    from GraphST.model import Encoder

    warnings.warn(
        "autozyme.graphst: running opt-in rank-32 approximate mode (coarse "
        "exploration only — can severely attenuate marker contrast even on large "
        "clusters and reduce median within-gene spatial variation by ~25%-65%; "
        "validate findings with default conservative mode).",
        UserWarning,
        stacklevel=3,
    )

    N, P = X.shape
    D = int(self.dim_output)
    k_rank = min(32, N, P)

    self.model = Encoder(self.dim_input, self.dim_output, self.graph_neigh).to(self.device)
    self.loss_CSL = nn.BCEWithLogitsLoss()

    eff_epochs = 48
    s_lo, s_hi = 0.25, 4.0
    strides = [
        s_lo + (s_hi - s_lo) * 0.5 * (1.0 + math.cos(math.pi * i / max(1, eff_epochs - 1)))
        for i in range(eff_epochs)
    ]

    with torch.no_grad():
        if precomputed_svd is not None:
            B_k, V_k = precomputed_svd
        else:
            B_k, V_k = _svd_subspace(
                torch, X, k_rank, seed=int(getattr(self, "random_seed", 0))
            )
        A2B_k = _apply_adj_twice(torch, A_dense, B_k)
        S4_sub = torch.mm(A2B_k.t(), A2B_k)
        S2_sub = torch.mm(A2B_k.t(), B_k)
        S2_sub_T = S2_sub.t().contiguous()
        del B_k

    W1_p = self.model.weight1
    W2_p = self.model.weight2

    lr0 = float(self.learning_rate)
    wd = float(self.weight_decay)
    beta1_0, beta2_0, eps = 0.9, 0.999, 1e-8
    scale_rec = 2.0 * float(self.alpha) / float(N * P)
    use_fused_adam = _has_cpu_fused_adam(torch)

    print("Begin to train ST data...")
    self.model.train()

    with torch.no_grad():
        W_t = torch.empty((k_rank, 2 * D), dtype=X.dtype)
        torch.mm(V_k.t(), W1_p, out=W_t[:, :D])
        torch.mm(V_k.t(), W2_p.t(), out=W_t[:, D:])

        m_W = torch.zeros_like(W_t)
        v_W = torch.zeros_like(W_t)
        buf_W = None if use_fused_adam else torch.empty_like(W_t)
        step_W = torch.tensor(0.0, dtype=torch.float32)
        fused_params_W = [W_t]
        fused_ms_W = [m_W]
        fused_vs_W = [v_W]
        fused_steps_W = [step_W]
        empty_list: list[Any] = []

        W1_c = torch.empty((k_rank, D), dtype=X.dtype)
        W2_c = torch.empty((k_rank, D), dtype=X.dtype)
        S4W1 = torch.empty((k_rank, D), dtype=X.dtype)
        S2W1 = torch.empty((k_rank, D), dtype=X.dtype)
        S2W2 = torch.empty((k_rank, D), dtype=X.dtype)
        W2GU = torch.empty((k_rank, D), dtype=X.dtype)
        GW1_rec = torch.empty((k_rank, D), dtype=X.dtype)
        G_cat = torch.empty((k_rank, 2 * D), dtype=X.dtype)
        G_W = torch.empty((D, D), dtype=X.dtype)
        G_U = torch.empty((D, D), dtype=X.dtype)
        fused_grads_W = [G_cat]

        cum_s = 0.0
        for s_t in strides:
            W1_c.copy_(W_t[:, :D])
            W2_c.copy_(W_t[:, D:])

            torch.mm(W2_c.t(), W2_c, out=G_W)
            torch.mm(S4_sub, W1_c, out=S4W1)
            torch.mm(W1_c.t(), S4W1, out=G_U)
            torch.mm(S4W1, G_W, out=GW1_rec)
            torch.mm(S2_sub, W2_c, out=S2W2)
            GW1_rec.sub_(S2W2).mul_(scale_rec)
            torch.mm(W2_c, G_U, out=W2GU)
            torch.mm(S2_sub_T, W1_c, out=S2W1)
            W2GU.sub_(S2W1).mul_(scale_rec)
            G_cat[:, :D].copy_(GW1_rec)
            G_cat[:, D:].copy_(W2GU)

            cum_s += s_t
            b1 = beta1_0 ** s_t
            b2 = beta2_0 ** s_t
            eff_step = cum_s / s_t
            if use_fused_adam:
                step_W.fill_(eff_step)
                torch._fused_adam_(
                    fused_params_W, fused_grads_W, fused_ms_W, fused_vs_W,
                    empty_list, fused_steps_W,
                    lr=lr0 * s_t, beta1=b1, beta2=b2,
                    weight_decay=wd, eps=eps, amsgrad=False, maximize=False,
                )
            else:
                step_size = (lr0 * s_t) / (1.0 - b1 ** eff_step)
                inv_bc2_sqrt = 1.0 / math.sqrt(1.0 - b2 ** eff_step)
                _adam_step_inplace(
                    torch, W_t, G_cat, m_W, v_W, step_size, inv_bc2_sqrt,
                    b1, b2, eps, wd, buf_W,
                )

        W1_t = W_t[:, :D]
        W2_t = W_t[:, D:]
        torch.mm(V_k, W1_t, out=W1_p)
        torch.mm(W2_t.t(), V_k.t(), out=W2_p)

    print("Optimization finished for ST data!")

    with torch.no_grad():
        self.model.eval()
        if k_rank < D:
            H_k = torch.mm(A2B_k, torch.mm(W1_t, W2_t.t()))
            emb_rec = torch.mm(H_k, V_k.t())
        else:
            U_f = torch.mm(A2B_k, W1_t)
            emb_rec = torch.mm(U_f, W2_p)
        self.emb = emb_rec
        self.loss_feat = F.mse_loss(X, emb_rec)
        if self.deconvolution:
            self.emb_rec = emb_rec
            return self.emb_rec
        self.emb_rec = emb_rec.detach().cpu().numpy()
        self.adata.obsm["emb"] = self.emb_rec
        return self.adata


def _fast_train(self):
    """Accelerated GraphST.train(): exact conservative default + opt-in approx."""
    if _ORIG_TRAIN is None:
        _prepare()
    if _native_disabled():
        return _ORIG_TRAIN(self)

    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import GraphST.GraphST as _gst_mod
    from GraphST.model import Encoder

    # Strict eligibility gates checked BEFORE touching self.model or RNG
    device = getattr(self, "device", None)
    if isinstance(device, str):
        device = torch.device(device)
    epochs_raw = getattr(self, "epochs", 0)
    lr_raw = float(getattr(self, "learning_rate", 0.0))
    wd_raw = float(getattr(self, "weight_decay", 0.0))
    if (
        getattr(self, "datatype", "10X") in ("Stereo", "Slide")
        or device is None
        or device.type != "cpu"
        or isinstance(epochs_raw, bool)
        or not isinstance(epochs_raw, (int, np.integer))
        or int(epochs_raw) <= 0
        or not (math.isfinite(lr_raw) and lr_raw >= 0.0)
        or not (math.isfinite(wd_raw) and wd_raw >= 0.0)
        or _gst_mod.Encoder is not _ORIG_ENCODER
    ):
        return _ORIG_TRAIN(self)

    X_raw = getattr(self, "features", None)
    A_dense = getattr(self, "adj", None)
    gn = getattr(self, "graph_neigh", None)
    lbl = getattr(self, "label_CSL", None)
    if (
        X_raw is None
        or A_dense is None
        or gn is None
        or lbl is None
        or X_raw.layout != torch.strided
        or X_raw.ndim != 2
        or X_raw.dtype != torch.float32
        or A_dense.layout != torch.strided
        or A_dense.ndim != 2
        or A_dense.dtype != torch.float32
        or gn.layout != torch.strided
        or gn.ndim != 2
        or gn.dtype != torch.float32
    ):
        return _ORIG_TRAIN(self)

    N, P = X_raw.shape
    D = int(getattr(self, "dim_output", 0))
    if (
        N <= 0
        or P <= 0
        or D <= 0
        or int(getattr(self, "dim_input", -1)) != P
        or A_dense.shape != (N, N)
        or gn.shape != (N, N)
    ):
        return _ORIG_TRAIN(self)

    if not (
        lbl.ndim == 2
        and lbl.shape == (N, 2)
        and bool((lbl[:, 0] == 1.0).all())
        and bool((lbl[:, 1] == 0.0).all())
    ):
        return _ORIG_TRAIN(self)

    if not (bool(torch.isfinite(X_raw).all()) and bool(torch.isfinite(A_dense).all())):
        return _ORIG_TRAIN(self)

    X = X_raw.contiguous()

    # Optional explicit opt-in fast approximate path (OFF by default)
    if get_approx_mode():
        if not (bool(torch.isfinite(gn).all()) and bool((gn.sum(dim=1) > 0).all())):
            return _ORIG_TRAIN(self)
        lr_req = float(self.learning_rate)
        approx_reason = None
        if bool(getattr(self, "deconvolution", False)):
            approx_reason = "deconvolution=True"
        elif int(self.epochs) != 600:
            approx_reason = f"epochs={self.epochs} != 600"
        elif not (_APPROX_LR_MIN <= lr_req <= _APPROX_LR_MAX):
            approx_reason = f"learning_rate={lr_req:g} outside [{_APPROX_LR_MIN:g}, {_APPROX_LR_MAX:g}]"
        elif float(self.alpha) <= 0.0:
            approx_reason = f"alpha={self.alpha} <= 0"
        elif N < 64 or P < 64 or D < 32:
            approx_reason = f"small shape (N={N}, P={P}, D={D}; requires N>=64, P>=64, D>=32)"
        else:
            k_rank = min(32, N, P)
            with torch.no_grad():
                B_k, V_k = _svd_subspace(
                    torch, X, k_rank, seed=int(getattr(self, "random_seed", 0))
                )
                spec_ok, er, uv_frac = _approx_spectral_ok(torch, X, B_k)
            if spec_ok:
                return _train_approx(self, torch, nn, F, X, A_dense, precomputed_svd=(B_k, V_k))
            approx_reason = (
                f"flat or unit-variance spectrum (rank-{k_rank} energy={er:.3f}, "
                f"unit_var_frac={uv_frac:.2f})"
            )
            del B_k, V_k
        warnings.warn(
            f"autozyme.graphst: approximate mode declined ({approx_reason}); "
            "falling back to exact conservative training.",
            UserWarning,
            stacklevel=2,
        )

    # Exact conservative path: build sparse readout mask first (fallback if degenerate)
    M_csr, MT_csr = _build_sparse_readout(torch, gn, N)
    if M_csr is None:
        return _ORIG_TRAIN(self)

    A_csr, AT_csr, a_sym = _dense_to_csr_i32(torch, A_dense, N)

    self.model = Encoder(self.dim_input, self.dim_output, self.graph_neigh).to(self.device)
    self.loss_CSL = nn.BCEWithLogitsLoss()

    epochs = int(self.epochs)
    lr = float(self.learning_rate)
    wd = float(self.weight_decay)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    alpha_w = float(self.alpha)
    beta_w = float(self.beta)
    scale_rec = 2.0 * alpha_w / float(N * P)
    scale_csl = beta_w / float(2 * N)
    has_csl = beta_w != 0.0

    # Exact FP32 algebraic Gram S2 = (A @ X)^T @ (A @ X) when A is symmetric & P < N:
    # replaces 2*N*P*D with 2*P^2*D per epoch (mathematically identical in FP32).
    use_s2 = a_sym and (alpha_w != 0.0) and (P < N) and (2 * epochs * D * (N - P) > N * P)
    S2 = None
    X_T = None
    if use_s2:
        with torch.no_grad():
            AX = torch.sparse.mm(A_csr, X)
            S2 = torch.mm(AX.t(), AX)
            del AX
    else:
        X_T = X.t().contiguous()

    W1_p = self.model.weight1
    W2_p = self.model.weight2
    Bw_p = self.model.disc.f_k.weight
    Bb_p = self.model.disc.f_k.bias

    arange_N = np.arange(N, dtype=np.int64)
    use_fused_adam = _has_cpu_fused_adam(torch)

    print("Begin to train ST data...")
    self.model.train()

    with torch.no_grad():
        if use_s2:
            # Row-major W_param = [W1^T; W2] of shape (2*D, P) for direct W_param @ S2
            W_param = torch.empty((2 * D, P), dtype=X.dtype)
            W_param[:D].copy_(W1_p.t())
            W_param[D:].copy_(W2_p)
            W1_T = W_param[:D]
            W2_v = W_param[D:]
            G_param = torch.empty((2 * D, P), dtype=X.dtype)
            G_W1_v = G_param[:D]
            G_W2_v = G_param[D:]
            Q_buf = torch.empty((N, D), dtype=X.dtype)
            WS2 = torch.empty((2 * D, P), dtype=X.dtype)
        else:
            # Column-major W_param = [W1, W2^T] of shape (P, 2*D) for optimal NN GEMMs
            W_param = torch.empty((P, 2 * D), dtype=X.dtype)
            W_param[:, :D].copy_(W1_p)
            W_param[:, D:].copy_(W2_p.t())
            W2_T = W_param[:, D:]
            G_param = torch.empty((P, 2 * D), dtype=X.dtype)
            QY = torch.empty((N, 2 * D), dtype=X.dtype)
            QU_cat = torch.empty((N, 2 * D), dtype=X.dtype)

        B = Bw_p[0].contiguous().clone()
        b = Bb_p.contiguous().clone()

        m_W = torch.zeros_like(W_param)
        v_W = torch.zeros_like(W_param)
        m_B = torch.zeros_like(B)
        v_B = torch.zeros_like(B)
        m_b = torch.zeros_like(b)
        v_b = torch.zeros_like(b)

        if use_fused_adam:
            step_W = torch.tensor(0.0, dtype=torch.float32)
            step_B = torch.tensor(0.0, dtype=torch.float32)
            step_b = torch.tensor(0.0, dtype=torch.float32)
            fused_params = [W_param, B, b]
            fused_ms = [m_W, m_B, m_b]
            fused_vs = [v_W, v_B, v_b]
            fused_steps = [step_W, step_B, step_b]
            empty_list: list[Any] = []
        else:
            buf_W = torch.empty_like(W_param)
            buf_B = torch.empty_like(B)
            buf_b = torch.empty_like(b)

        Q_both = torch.empty((N, 2 * D), dtype=X.dtype)
        emb_both = torch.empty((N, 2 * D), dtype=X.dtype)
        n_2N = torch.empty((2 * N, D), dtype=X.dtype)
        g_2N = torch.empty((2 * N, D), dtype=X.dtype)
        gB_2N = torch.empty((2 * N, D), dtype=X.dtype)
        u_2N = torch.empty((2 * N, D), dtype=X.dtype)
        grad_g_2N = torch.empty((2 * N, D), dtype=X.dtype)
        dv_both = torch.empty((N, 2 * D), dtype=X.dtype)
        gz_both = torch.empty((N, 2 * D), dtype=X.dtype)
        G_W = torch.empty((D, D), dtype=X.dtype)
        G_U = torch.empty((D, D), dtype=X.dtype)
        grad_B = torch.zeros((D, D), dtype=X.dtype)
        grad_b = torch.zeros((1,), dtype=X.dtype)
        grad_U = torch.empty((N, D), dtype=X.dtype)
        if use_fused_adam:
            fused_grads = [G_param, grad_B, grad_b]

        last_ids = None
        last_z = None
        last_s1 = last_s2 = last_s1a = last_s2a = None

        for step in range(1, epochs + 1):
            # Exact upstream RNG draw order: np.random.permutation(np.arange(N))
            ids = np.random.permutation(arange_N)
            last_ids = ids
            ids_t = torch.from_numpy(ids).to(torch.long)

            # 1. Forward feature projection
            if use_s2:
                torch.mm(W2_v, W2_v.t(), out=G_W)
                torch.mm(X, W1_T.t(), out=Q_buf)
                Q = Q_buf
            else:
                torch.mm(W2_T.t(), W2_T, out=G_W)
                torch.mm(X, W_param, out=QY)
                Q = QY[:, :D]
                Y = QY[:, D:]

            # 2. Sparse graph propagation for positive & negative branches
            if has_csl:
                Q_both[:, :D].copy_(Q)
                torch.index_select(Q, 0, ids_t, out=Q_both[:, D:])
                z_both = torch.sparse.mm(A_csr, Q_both)
                z = z_both[:, :D]
            else:
                z = torch.sparse.mm(A_csr, Q)
            last_z = z
            U = torch.sparse.mm(A_csr, z)

            # 3. Contrastive forward + backward (vertical 2N batched GEMMs)
            if has_csl:
                torch.clamp(z_both, min=0.0, out=emb_both)
                emb = emb_both[:, :D]
                emba = emb_both[:, D:]

                v_both = torch.sparse.mm(M_csr, emb_both)
                n_2N[:N].copy_(v_both[:, :D])
                n_2N[N:].copy_(v_both[:, D:])
                vn_2N = n_2N.norm(p=2, dim=1, keepdim=True)
                inv_vn_2N = vn_2N.clamp(min=1e-12).reciprocal_()
                n_2N.mul_(inv_vn_2N)
                torch.sigmoid(n_2N, out=g_2N)

                torch.mm(g_2N, B.t(), out=gB_2N)
                g_B = gB_2N[:N]
                ga_B = gB_2N[N:]
                b_val = b.item()

                s1 = (emb * g_B).sum(1).add_(b_val)
                s2 = (emba * g_B).sum(1).add_(b_val)
                s1a = (emba * ga_B).sum(1).add_(b_val)
                s2a = (emb * ga_B).sum(1).add_(b_val)
                if step == epochs:
                    last_s1, last_s2, last_s1a, last_s2a = s1, s2, s1a, s2a

                ds1 = torch.sigmoid(s1).sub_(1.0).mul_(scale_csl)
                ds2 = torch.sigmoid(s2).mul_(scale_csl)
                ds1a = torch.sigmoid(s1a).sub_(1.0).mul_(scale_csl)
                ds2a = torch.sigmoid(s2a).mul_(scale_csl)

                grad_b.fill_(
                    ds1.sum().item()
                    + ds2.sum().item()
                    + ds1a.sum().item()
                    + ds2a.sum().item()
                )
                torch.mul(emb, ds1[:, None], out=u_2N[:N]).addcmul_(emba, ds2[:, None])
                torch.mul(emba, ds1a[:, None], out=u_2N[N:]).addcmul_(emb, ds2a[:, None])

                torch.mm(u_2N.t(), g_2N, out=grad_B)
                torch.mm(u_2N, B, out=grad_g_2N)

                # Overwrite emb_both in place with exact ReLU derivative mask (1 iff z > 0, else 0)
                emb_both.sign_()

                grad_emb = g_B * ds1[:, None]
                grad_emb.addcmul_(ga_B, ds2a[:, None])
                grad_emba = g_B * ds2[:, None]
                grad_emba.addcmul_(ga_B, ds1a[:, None])

                dn_2N = grad_g_2N.mul_(g_2N).mul_(1.0 - g_2N)
                dot_2N = (dn_2N * n_2N).sum(1, keepdim=True).mul_(vn_2N > 1e-12)
                dn_2N.addcmul_(dot_2N, n_2N, value=-1.0).mul_(inv_vn_2N)
                dv_both[:, :D].copy_(dn_2N[:N])
                dv_both[:, D:].copy_(dn_2N[N:])

                demb_both = torch.sparse.mm(MT_csr, dv_both)
                grad_emb.add_(demb_both[:, :D])
                grad_emba.add_(demb_both[:, D:])

                grad_z_csl = grad_emb.mul_(emb_both[:, :D])
                gz_both[:, D:].copy_(grad_emba).mul_(emb_both[:, D:])
            else:
                grad_B.zero_()
                grad_b.zero_()

            # 4. Reconstruction backward (no N x P materialization)
            torch.mm(U.t(), U, out=G_U)
            torch.mm(U, G_W, out=grad_U)

            if use_s2:
                grad_U.mul_(scale_rec)
                if has_csl:
                    gz_both[:, :D] = torch.sparse.mm(AT_csr, grad_U).add_(grad_z_csl)
                    gQ_both = torch.sparse.mm(AT_csr, gz_both)
                    grad_Q = gQ_both[:, :D].clone()
                    grad_Q.index_add_(0, ids_t, gQ_both[:, D:])
                else:
                    grad_Q = torch.sparse.mm(AT_csr, torch.sparse.mm(AT_csr, grad_U))

                torch.mm(W_param, S2, out=WS2)
                torch.mm(grad_Q.t(), X, out=G_W1_v)
                G_W1_v.add_(WS2[D:], alpha=-scale_rec)
                torch.mm(G_U, W2_v, out=G_W2_v)
                G_W2_v.sub_(WS2[:D]).mul_(scale_rec)
            else:
                grad_U.sub_(Y).mul_(scale_rec)
                if has_csl:
                    gz_both[:, :D] = torch.sparse.mm(AT_csr, grad_U).add_(grad_z_csl)
                    gQ_both = torch.sparse.mm(AT_csr, gz_both)
                    grad_Q = QU_cat[:, :D]
                    grad_Q.copy_(gQ_both[:, :D])
                    grad_Q.index_add_(0, ids_t, gQ_both[:, D:])
                else:
                    QU_cat[:, :D].copy_(
                        torch.sparse.mm(AT_csr, torch.sparse.mm(AT_csr, grad_U))
                    )
                QU_cat[:, D:].copy_(U)

                torch.mm(X_T, QU_cat, out=G_param)
                G_param[:, D:].neg_().addmm_(W2_T, G_U).mul_(scale_rec)

            # 5. Exact FP32 Adam step
            if use_fused_adam:
                step_W.fill_(float(step))
                step_B.fill_(float(step))
                step_b.fill_(float(step))
                torch._fused_adam_(
                    fused_params, fused_grads, fused_ms, fused_vs,
                    empty_list, fused_steps,
                    lr=lr, beta1=beta1, beta2=beta2,
                    weight_decay=wd, eps=eps, amsgrad=False, maximize=False,
                )
            else:
                step_size = lr / (1.0 - beta1 ** step)
                inv_bc2_sqrt = 1.0 / math.sqrt(1.0 - beta2 ** step)
                _adam_step_inplace(
                    torch, W_param, G_param, m_W, v_W, step_size, inv_bc2_sqrt,
                    beta1, beta2, eps, wd, buf_W,
                )
                _adam_step_inplace(
                    torch, B, grad_B, m_B, v_B, step_size, inv_bc2_sqrt,
                    beta1, beta2, eps, wd, buf_B,
                )
                _adam_step_inplace(
                    torch, b, grad_b, m_b, v_b, step_size, inv_bc2_sqrt,
                    beta1, beta2, eps, wd, buf_b,
                )

        # Synchronize trained weights & attributes back onto self.model / self
        if use_s2:
            W1_p.copy_(W_param[:D].t())
            W2_p.copy_(W_param[D:])
        else:
            W1_p.copy_(W_param[:, :D])
            W2_p.copy_(W_param[:, D:].t())
        Bw_p[0].copy_(B)
        Bb_p.copy_(b)
        if last_ids is not None:
            self.features_a = X[torch.from_numpy(last_ids).to(torch.long)]
        if last_z is not None:
            self.hiden_feat = last_z.clone()
        if last_s1 is not None:
            self.loss_sl_1 = self.loss_CSL(torch.stack([last_s1, last_s2], dim=1), lbl)
            self.loss_sl_2 = self.loss_CSL(torch.stack([last_s1a, last_s2a], dim=1), lbl)

    print("Optimization finished for ST data!")

    with torch.no_grad():
        self.model.eval()
        z_f = torch.sparse.mm(A_csr, torch.mm(X, W1_p))
        U_f = torch.sparse.mm(A_csr, z_f)
        emb_rec = torch.mm(U_f, W2_p)
        self.emb = emb_rec
        self.loss_feat = F.mse_loss(X, emb_rec)
        if self.deconvolution:
            self.emb_rec = emb_rec
            return self.emb_rec
        self.emb_rec = emb_rec.detach().cpu().numpy()
        self.adata.obsm["emb"] = self.emb_rec
        return self.adata


def _load_smoke_module(task_dir: str):
    import importlib.util

    smoke_path = Path(task_dir) / "attest" / "smoke.py"
    spec = importlib.util.spec_from_file_location("_autozyme_graphst_smoke", smoke_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load smoke module from {smoke_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _smoke_load(task_dir: str, tier: str = "small", threads: int = 1) -> dict[str, Any]:
    """Load tier input identically for baseline and patched (no precomputation)."""
    smoke_mod = _load_smoke_module(task_dir)
    return {
        "model": smoke_mod.load(Path(task_dir), tier=tier, threads=threads),
        "smoke": smoke_mod,
    }


def _smoke_call(ctx: dict[str, Any]) -> Any:
    """Execute the canonical upstream API call under the active patch."""
    return ctx["smoke"].call(ctx["model"])


def _smoke_save(result: Any, out_dir: str, *, tier: str = "small") -> None:
    """Persist outputs matching reference.py for evaluate.py."""
    import numpy as np

    out = Path(out_dir)
    out.mkdir(exist_ok=True, parents=True)
    np.savez(
        out / "result.npz",
        emb=result.obsm["emb"],
        spots=np.asarray(result.obs_names, dtype=str),
        genes=np.asarray(result.var_names[result.var.highly_variable], dtype=str),
    )


register_patch(
    name="graphst",
    targets=[
        ("GraphST.GraphST.GraphST", "train", _fast_train),
    ],
    prepare=_prepare,
    tested_against="GraphST 1.1.1",
    tested_upstream_versions={"GraphST": ["1.1.1"]},
    smoke={"load": _smoke_load, "call": _smoke_call, "save": _smoke_save},
)
