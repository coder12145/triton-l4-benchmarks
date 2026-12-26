"""Fused RMSNorm (fwd + deterministic bwd) and Fused Add + RMSNorm Triton kernels."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


def _select_num_warps(block_n: int) -> int:
    if block_n <= 1024:
        return 4
    if block_n <= 4096:
        return 8
    return 16


@triton.jit
def _rmsnorm_fwd_infer_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    stride_x,
    stride_y,
    N,
    eps,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    mean_sq = tl.sum(x * x, axis=0) / N
    rstd = tl.rsqrt(mean_sq + eps)

    y = x * rstd * w
    tl.store(y_ptr + row * stride_y + cols, y.to(y_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _rmsnorm_fwd_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    rstd_ptr,
    stride_x,
    stride_y,
    N,
    eps,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    mean_sq = tl.sum(x * x, axis=0) / N
    rstd = tl.rsqrt(mean_sq + eps)
    tl.store(rstd_ptr + row, rstd)

    y = x * rstd * w
    tl.store(y_ptr + row * stride_y + cols, y.to(y_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _rmsnorm_bwd_kernel(
    dy_ptr,
    x_ptr,
    w_ptr,
    rstd_ptr,
    dx_ptr,
    partial_dw_ptr,
    stride_dy,
    stride_x,
    stride_dx,
    M,
    N,
    GROUP_SIZE,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    dw_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

    row_i64 = pid
    while row_i64 < M:
        x = tl.load(x_ptr + row_i64 * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + row_i64 * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row_i64).to(tl.float32)

        x_hat = x * rstd
        dw_acc += dy * x_hat

        m = dy * w
        c = tl.sum(m * x_hat, axis=0) / N
        dx = rstd * (m - x_hat * c)
        tl.store(dx_ptr + row_i64 * stride_dx + cols, dx.to(dx_ptr.dtype.element_ty), mask=mask)
        row_i64 += GROUP_SIZE

    tl.store(partial_dw_ptr + pid * N + cols, dw_acc, mask=mask)


@triton.jit
def _add_rmsnorm_fwd_kernel(
    x_ptr,
    res_ptr,
    w_ptr,
    y_ptr,
    h_ptr,
    stride_x,
    stride_res,
    stride_y,
    stride_h,
    N,
    eps,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    res = tl.load(res_ptr + row * stride_res + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    h = x + res
    tl.store(h_ptr + row * stride_h + cols, h.to(h_ptr.dtype.element_ty), mask=mask)

    mean_sq = tl.sum(h * h, axis=0) / N
    rstd = tl.rsqrt(mean_sq + eps)
    y = h * rstd * w
    tl.store(y_ptr + row * stride_y + cols, y.to(y_ptr.dtype.element_ty), mask=mask)


class FusedRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        if not x.is_cuda or not weight.is_cuda:
            raise ValueError("fused_rmsnorm requires CUDA tensors.")
        orig_shape = x.shape
        N = orig_shape[-1]
        assert N <= 8192, f"fused_rmsnorm supports hidden dim N <= 8192, got {N}."
        assert weight.shape == (N,), f"weight must have shape ({N},), got {tuple(weight.shape)}."

        x_2d = x.contiguous().view(-1, N)
        w_c = weight.contiguous()
        M = x_2d.shape[0]

        y_2d = torch.empty_like(x_2d)
        rstd = torch.empty((M,), device=x.device, dtype=torch.float32)

        if M > 0:
            block_n = triton.next_power_of_2(N)
            num_warps = _select_num_warps(block_n)
            _rmsnorm_fwd_kernel[(M,)](
                x_2d,
                w_c,
                y_2d,
                rstd,
                x_2d.stride(0),
                y_2d.stride(0),
                N,
                eps,
                BLOCK_N=block_n,
                num_warps=num_warps,
            )

        ctx.save_for_backward(x_2d, w_c, rstd)
        ctx.orig_shape = orig_shape
        ctx.N = N
        return y_2d.view(orig_shape)

    @staticmethod
    def backward(ctx, dy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, None]:
        x_2d, w_c, rstd = ctx.saved_tensors
        N = ctx.N
        M = x_2d.shape[0]
        dy_2d = dy.contiguous().view(M, N)
        dx_2d = torch.empty_like(x_2d)

        if M == 0:
            return dx_2d.view(ctx.orig_shape), torch.zeros_like(w_c), None

        group_size = min(M, 128)
        partial_dw = torch.empty((group_size, N), device=x_2d.device, dtype=torch.float32)
        block_n = triton.next_power_of_2(N)
        num_warps = _select_num_warps(block_n)

        _rmsnorm_bwd_kernel[(group_size,)](
            dy_2d,
            x_2d,
            w_c,
            rstd,
            dx_2d,
            partial_dw,
            dy_2d.stride(0),
            x_2d.stride(0),
            dx_2d.stride(0),
            M,
            N,
            group_size,
            BLOCK_N=block_n,
            num_warps=num_warps,
        )

        dw = partial_dw.sum(dim=0).to(w_c.dtype)
        return dx_2d.view(ctx.orig_shape), dw, None


def _rmsnorm_fwd_infer(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if not x.is_cuda or not weight.is_cuda:
        raise ValueError("fused_rmsnorm requires CUDA tensors.")
    orig_shape = x.shape
    N = orig_shape[-1]
    assert N <= 8192, f"fused_rmsnorm supports hidden dim N <= 8192, got {N}."
    assert weight.shape == (N,), f"weight must have shape ({N},), got {tuple(weight.shape)}."

    x_2d = x.contiguous().view(-1, N)
    w_c = weight.contiguous()
    M = x_2d.shape[0]
    y_2d = torch.empty_like(x_2d)

    if M > 0:
        block_n = triton.next_power_of_2(N)
        num_warps = _select_num_warps(block_n)
        _rmsnorm_fwd_infer_kernel[(M,)](
            x_2d,
            w_c,
            y_2d,
            x_2d.stride(0),
            y_2d.stride(0),
            N,
            eps,
            BLOCK_N=block_n,
            num_warps=num_warps,
        )

    return y_2d.view(orig_shape)


def fused_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Compute RMSNorm(x) * weight in a single fused Triton pass (zero-autograd fast path for inference)."""
    if not torch.is_grad_enabled() or not (x.requires_grad or weight.requires_grad):
        return _rmsnorm_fwd_infer(x, weight, eps)
    return FusedRMSNormFn.apply(x, weight, eps)


def fused_add_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    inplace_residual: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute (RMSNorm(x + residual) * weight, x + residual) in a single SRAM pass.

    When inplace_residual=True, updates residual in place (2R + 1W instead of 2R + 2W).
    """
    if not x.is_cuda or not residual.is_cuda or not weight.is_cuda:
        raise ValueError("fused_add_rmsnorm requires CUDA tensors.")
    if x.shape != residual.shape:
        raise ValueError(f"Shape mismatch: x={tuple(x.shape)}, residual={tuple(residual.shape)}.")

    orig_shape = x.shape
    N = orig_shape[-1]
    assert N <= 8192, f"fused_add_rmsnorm supports hidden dim N <= 8192, got {N}."
    assert weight.shape == (N,), f"weight must have shape ({N},), got {tuple(weight.shape)}."

    x_2d = x.contiguous().view(-1, N)
    if inplace_residual:
        if not residual.is_contiguous():
            raise ValueError("residual must be contiguous when inplace_residual=True.")
        res_2d = residual.view(-1, N)
        h_2d = res_2d
    else:
        res_2d = residual.contiguous().view(-1, N)
        h_2d = torch.empty_like(x_2d)

    w_c = weight.contiguous()
    M = x_2d.shape[0]
    y_2d = torch.empty_like(x_2d)

    if M > 0:
        block_n = triton.next_power_of_2(N)
        num_warps = _select_num_warps(block_n)
        _add_rmsnorm_fwd_kernel[(M,)](
            x_2d,
            res_2d,
            w_c,
            y_2d,
            h_2d,
            x_2d.stride(0),
            res_2d.stride(0),
            y_2d.stride(0),
            h_2d.stride(0),
            N,
            eps,
            BLOCK_N=block_n,
            num_warps=num_warps,
        )

    out_res = residual if inplace_residual else h_2d.view(orig_shape)
    return y_2d.view(orig_shape), out_res
