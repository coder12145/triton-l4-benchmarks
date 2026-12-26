"""Liger/CCE-style Chunked Fused Linear + Cross-Entropy Triton kernel.

Avoids ever materializing the full (M, V) logits or FP32 softmax matrix by projecting
and differentiating one token chunk at a time. Uses an internal gradient scale factor
(_GRAD_SCALE = 32.0) to prevent FP16 underflow for large vocabularies (e.g., V = 128,256).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_GRAD_SCALE = 32.0


@triton.jit
def _chunked_ce_fwd_bwd_kernel(
    logits_ptr,
    targets_ptr,
    loss_ptr,
    stride_m,
    V,
    ignore_index,
    grad_scale,
    COMPUTE_GRAD: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    row_ptr = logits_ptr + row * stride_m

    t = tl.load(targets_ptr + row).to(tl.int64)
    valid = (t != ignore_index) & (t >= 0) & (t < V)

    # Pass 1: Online log-sum-exp (Milakov-Gimelshein)
    m = -float("inf")
    d = 0.0
    for col_start in range(0, V, BLOCK_V):
        cols = col_start + tl.arange(0, BLOCK_V)
        mask = cols < V
        z = tl.load(row_ptr + cols, mask=mask, other=-float("inf")).to(tl.float32)
        chunk_max = tl.max(z, axis=0)
        new_m = tl.maximum(m, chunk_max)
        d = d * tl.exp(m - new_m) + tl.sum(tl.exp(z - new_m), axis=0)
        m = new_m

    lse = m + tl.log(d)
    safe_t = tl.where(valid, t, 0)
    z_t = tl.load(row_ptr + safe_t, mask=valid, other=0.0).to(tl.float32)
    loss = tl.where(valid, lse - z_t, 0.0)
    tl.store(loss_ptr + row, loss)

    # Pass 2: In-place scaled gradient overwrite dlogits = grad_scale * (softmax - one_hot)
    if COMPUTE_GRAD:
        for col_start in range(0, V, BLOCK_V):
            cols = (col_start + tl.arange(0, BLOCK_V)).to(tl.int64)
            mask = cols < V
            z = tl.load(row_ptr + cols, mask=mask & valid, other=-float("inf")).to(tl.float32)
            prob = tl.exp(z - lse)
            grad = tl.where(valid, grad_scale * (prob - tl.where(cols == t, 1.0, 0.0)), 0.0)
            tl.store(row_ptr + cols, grad.to(logits_ptr.dtype.element_ty), mask=mask)


class FusedLinearCrossEntropyFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        ignore_index: int = -100,
        chunk_size: int = 512,
    ) -> torch.Tensor:
        if not (hidden.is_cuda and weight.is_cuda and targets.is_cuda):
            raise ValueError("fused_linear_cross_entropy requires CUDA tensors.")
        orig_shape = hidden.shape
        D = orig_shape[-1]
        if weight.ndim != 2 or weight.shape[1] != D:
            raise ValueError(f"weight must have shape (V, {D}), got {tuple(weight.shape)}.")

        H = hidden.contiguous().view(-1, D)
        W = weight.contiguous()
        T = targets.contiguous().view(-1)
        M = H.shape[0]
        V = W.shape[0]

        if T.shape[0] != M:
            raise ValueError(f"targets count ({T.shape[0]}) must match flattened tokens ({M}).")

        valid_mask = (T != ignore_index) & (T >= 0) & (T < V)
        n_valid = max(int(valid_mask.sum().item()), 1)

        compute_grad = bool(ctx.needs_input_grad[0] or ctx.needs_input_grad[1])
        dH = torch.empty_like(H) if ctx.needs_input_grad[0] else None
        dW = torch.zeros_like(W) if ctx.needs_input_grad[1] else None
        total_loss = torch.zeros((), device=H.device, dtype=torch.float32)

        inv_scale_f = 1.0 / (_GRAD_SCALE * float(n_valid))
        block_v = 4096

        for start in range(0, M, chunk_size):
            end = min(start + chunk_size, M)
            H_c = H[start:end]
            T_c = T[start:end]
            C = end - start

            logits_c = torch.matmul(H_c, W.T)
            loss_c = torch.empty((C,), device=H.device, dtype=torch.float32)

            _chunked_ce_fwd_bwd_kernel[(C,)](
                logits_c,
                T_c,
                loss_c,
                logits_c.stride(0),
                V,
                ignore_index,
                _GRAD_SCALE,
                COMPUTE_GRAD=compute_grad,
                BLOCK_V=block_v,
                num_warps=8,
            )

            total_loss += loss_c.sum()

            if dH is not None:
                dH[start:end] = (torch.matmul(logits_c, W).float() * inv_scale_f).to(H.dtype)
            if dW is not None:
                dW.addmm_(logits_c.T, H_c, beta=1.0, alpha=inv_scale_f)

            del logits_c, loss_c

        mean_loss = total_loss / float(n_valid)
        ctx.dH = dH
        ctx.dW = dW
        ctx.orig_shape = orig_shape
        return mean_loss

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None, None, None, None]:
        dH = None
        dW = None

        if ctx.dH is not None:
            ctx.dH.mul_(grad_output.to(ctx.dH.dtype))
            dH = ctx.dH.view(ctx.orig_shape)
            ctx.dH = None
        if ctx.dW is not None:
            ctx.dW.mul_(grad_output.to(ctx.dW.dtype))
            dW = ctx.dW
            ctx.dW = None

        return dH, dW, None, None, None


def fused_linear_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = -100,
    chunk_size: int = 512,
) -> torch.Tensor:
    """Compute Cross-Entropy loss from hidden states and LM-head weight without materializing (M, V) logits."""
    return FusedLinearCrossEntropyFn.apply(hidden, weight, targets, ignore_index, chunk_size)
