"""Liger-style chunked online-LSE Fused Cross-Entropy Triton kernel (avoids (M, V) FP32 softmax)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _cross_entropy_fwd_kernel(
    logits_ptr,
    targets_ptr,
    loss_ptr,
    lse_ptr,
    stride_m,
    V,
    ignore_index,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    row_ptr = logits_ptr + row * stride_m

    t = tl.load(targets_ptr + row).to(tl.int64)
    valid = (t != ignore_index) & (t >= 0) & (t < V)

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

    tl.store(lse_ptr + row, lse)
    tl.store(loss_ptr + row, loss)


@triton.jit
def _cross_entropy_bwd_kernel(
    logits_ptr,
    targets_ptr,
    lse_ptr,
    dlogits_ptr,
    grad_scale_ptr,
    stride_m,
    stride_dm,
    V,
    ignore_index,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    row_ptr = logits_ptr + row * stride_m
    drow_ptr = dlogits_ptr + row * stride_dm

    t = tl.load(targets_ptr + row).to(tl.int64)
    valid = (t != ignore_index) & (t >= 0) & (t < V)
    lse = tl.load(lse_ptr + row).to(tl.float32)
    scale = tl.load(grad_scale_ptr).to(tl.float32)

    for col_start in range(0, V, BLOCK_V):
        cols = (col_start + tl.arange(0, BLOCK_V)).to(tl.int64)
        mask = cols < V
        z = tl.load(row_ptr + cols, mask=mask & valid, other=-float("inf")).to(tl.float32)
        prob = tl.exp(z - lse)
        grad = tl.where(valid, scale * (prob - tl.where(cols == t, 1.0, 0.0)), 0.0)
        tl.store(drow_ptr + cols, grad.to(dlogits_ptr.dtype.element_ty), mask=mask)


class FusedCrossEntropyFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        logits: torch.Tensor,
        targets: torch.Tensor,
        ignore_index: int = -100,
        inplace: bool = False,
    ) -> torch.Tensor:
        if not logits.is_cuda or not targets.is_cuda:
            raise ValueError("fused_cross_entropy requires CUDA tensors.")
        if logits.ndim != 2:
            raise ValueError(f"logits must be 2D (M, V), got {tuple(logits.shape)}.")
        if targets.ndim != 1 or targets.shape[0] != logits.shape[0]:
            raise ValueError(
                f"targets must be 1D ({logits.shape[0]},), got {tuple(targets.shape)}."
            )

        logits_c = logits if inplace and logits.is_contiguous() else logits.contiguous()
        targets_c = targets.contiguous()
        M, V = logits_c.shape

        loss_per_row = torch.empty((M,), device=logits.device, dtype=torch.float32)
        lse = torch.empty((M,), device=logits.device, dtype=torch.float32)
        block_v = 4096

        if M > 0:
            _cross_entropy_fwd_kernel[(M,)](
                logits_c,
                targets_c,
                loss_per_row,
                lse,
                logits_c.stride(0),
                V,
                ignore_index,
                BLOCK_V=block_v,
                num_warps=8,
            )

        valid_mask = (targets_c != ignore_index) & (targets_c >= 0) & (targets_c < V)
        n_valid = valid_mask.sum().to(torch.float32).clamp_min(1.0)
        mean_loss = loss_per_row.sum() / n_valid

        ctx.save_for_backward(logits_c, targets_c, lse, n_valid)
        ctx.ignore_index = ignore_index
        ctx.inplace = inplace
        ctx.block_v = block_v
        return mean_loss

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None, None, None]:
        logits_c, targets_c, lse, n_valid = ctx.saved_tensors
        M, V = logits_c.shape
        dlogits = logits_c if ctx.inplace else torch.empty_like(logits_c)

        if M > 0:
            grad_scale = grad_output.to(torch.float32) / n_valid
            _cross_entropy_bwd_kernel[(M,)](
                logits_c,
                targets_c,
                lse,
                dlogits,
                grad_scale,
                logits_c.stride(0),
                dlogits.stride(0),
                V,
                ctx.ignore_index,
                BLOCK_V=ctx.block_v,
                num_warps=8,
            )

        return dlogits, None, None, None


def fused_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = -100,
    inplace: bool = False,
) -> torch.Tensor:
    """Compute mean Cross-Entropy loss without materializing the (M, V) FP32 softmax matrix.

    Args:
        logits: Input logits of shape (M, V).
        targets: Integer class indices of shape (M,).
        ignore_index: Target index ignored in loss and gradient computation.
        inplace: If True, overwrites logits with dlogits during backward to save an extra (M, V) allocation.
    """
    return FusedCrossEntropyFn.apply(logits, targets, ignore_index, inplace)
