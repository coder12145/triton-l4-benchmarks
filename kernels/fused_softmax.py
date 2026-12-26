"""Fused Row Softmax Triton kernels (single-pass SRAM and online tiled)."""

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
def _softmax_sram_kernel(
    x_ptr,
    y_ptr,
    stride_x,
    stride_y,
    N,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=-float("inf")).to(tl.float32)
    row_max = tl.max(x, axis=0)
    num = tl.exp(x - row_max)
    denom = tl.sum(num, axis=0)
    y = num / denom

    tl.store(y_ptr + row * stride_y + cols, y.to(y_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _softmax_online_tiled_kernel(
    x_ptr,
    y_ptr,
    stride_x,
    stride_y,
    N,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    row_x = x_ptr + row * stride_x
    row_y = y_ptr + row * stride_y

    # Pass 1: Milakov-Gimelshein online (m, d) accumulation
    m = -float("inf")
    d = 0.0
    for col_start in range(0, N, BLOCK_N):
        cols = col_start + tl.arange(0, BLOCK_N)
        mask = cols < N
        x = tl.load(row_x + cols, mask=mask, other=-float("inf")).to(tl.float32)
        chunk_max = tl.max(x, axis=0)
        new_m = tl.maximum(m, chunk_max)
        d = d * tl.exp(m - new_m) + tl.sum(tl.exp(x - new_m), axis=0)
        m = new_m

    inv_d = 1.0 / d

    # Pass 2: Normalize and write output
    for col_start in range(0, N, BLOCK_N):
        cols = col_start + tl.arange(0, BLOCK_N)
        mask = cols < N
        x = tl.load(row_x + cols, mask=mask, other=-float("inf")).to(tl.float32)
        y = tl.exp(x - m) * inv_d
        tl.store(row_y + cols, y.to(y_ptr.dtype.element_ty), mask=mask)


def fused_softmax(x: torch.Tensor) -> torch.Tensor:
    """Compute numerically stable softmax along the last dimension using Triton."""
    if not x.is_cuda:
        raise ValueError("fused_softmax requires a CUDA tensor.")
    orig_shape = x.shape
    N = orig_shape[-1]
    x_2d = x.contiguous().view(-1, N)
    M = x_2d.shape[0]
    y_2d = torch.empty_like(x_2d)

    if M == 0 or N == 0:
        return y_2d.view(orig_shape)

    if N <= 8192:
        block_n = triton.next_power_of_2(N)
        num_warps = _select_num_warps(block_n)
        _softmax_sram_kernel[(M,)](
            x_2d,
            y_2d,
            x_2d.stride(0),
            y_2d.stride(0),
            N,
            BLOCK_N=block_n,
            num_warps=num_warps,
        )
    else:
        block_n = 4096
        _softmax_online_tiled_kernel[(M,)](
            x_2d,
            y_2d,
            x_2d.stride(0),
            y_2d.stride(0),
            N,
            BLOCK_N=block_n,
            num_warps=8,
        )

    return y_2d.view(orig_shape)
