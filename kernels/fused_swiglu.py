"""Fused SwiGLU (silu(a) * b) Triton kernels with autograd forward and backward."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


_SWIGLU_CONFIGS = [
    triton.Config({"BLOCK_SIZE": 512}, num_warps=4),
    triton.Config({"BLOCK_SIZE": 1024}, num_warps=4),
    triton.Config({"BLOCK_SIZE": 2048}, num_warps=8),
    triton.Config({"BLOCK_SIZE": 4096}, num_warps=8),
]


@triton.autotune(configs=_SWIGLU_CONFIGS, key=["n_elements"])
@triton.jit
def _swiglu_fwd_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    a = tl.load(a_ptr + offsets, mask=mask, other=0.0)
    b = tl.load(b_ptr + offsets, mask=mask, other=0.0)

    a_f32 = a.to(tl.float32)
    b_f32 = b.to(tl.float32)
    silu_a = a_f32 * tl.sigmoid(a_f32)
    out = silu_a * b_f32

    tl.store(out_ptr + offsets, out.to(out_ptr.dtype.element_ty), mask=mask)


@triton.autotune(configs=_SWIGLU_CONFIGS, key=["n_elements"])
@triton.jit
def _swiglu_bwd_kernel(
    dy_ptr,
    a_ptr,
    b_ptr,
    da_ptr,
    db_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    dy = tl.load(dy_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    a = tl.load(a_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + offsets, mask=mask, other=0.0).to(tl.float32)

    s = tl.sigmoid(a)
    silu_a = a * s
    db = dy * silu_a
    da = dy * b * s * (1.0 + a * (1.0 - s))

    tl.store(da_ptr + offsets, da.to(da_ptr.dtype.element_ty), mask=mask)
    tl.store(db_ptr + offsets, db.to(db_ptr.dtype.element_ty), mask=mask)


def _swiglu_fwd_impl(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if not a.is_cuda or not b.is_cuda:
        raise ValueError("fused_swiglu requires CUDA tensors.")
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: a={tuple(a.shape)}, b={tuple(b.shape)}.")
    if a.dtype != b.dtype:
        raise ValueError(f"Dtype mismatch: a={a.dtype}, b={b.dtype}.")

    a_c = a.contiguous()
    b_c = b.contiguous()
    out = torch.empty_like(a_c)
    n_elements = a_c.numel()

    if n_elements > 0:
        grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
        _swiglu_fwd_kernel[grid](a_c, b_c, out, n_elements)

    return out


class FusedSwiGLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        if not a.is_cuda or not b.is_cuda:
            raise ValueError("fused_swiglu requires CUDA tensors.")
        if a.shape != b.shape:
            raise ValueError(f"Shape mismatch: a={tuple(a.shape)}, b={tuple(b.shape)}.")
        if a.dtype != b.dtype:
            raise ValueError(f"Dtype mismatch: a={a.dtype}, b={b.dtype}.")

        a_c = a.contiguous()
        b_c = b.contiguous()
        out = torch.empty_like(a_c)
        n_elements = a_c.numel()

        if n_elements > 0:
            grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
            _swiglu_fwd_kernel[grid](a_c, b_c, out, n_elements)

        ctx.save_for_backward(a_c, b_c)
        return out

    @staticmethod
    def backward(ctx, dy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        a_c, b_c = ctx.saved_tensors
        dy_c = dy.contiguous()
        da = torch.empty_like(a_c)
        db = torch.empty_like(b_c)
        n_elements = a_c.numel()

        if n_elements > 0:
            grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
            _swiglu_bwd_kernel[grid](dy_c, a_c, b_c, da, db, n_elements)

        return da, db


def fused_swiglu(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Compute F.silu(a) * b using a single fused Triton kernel (zero-autograd fast path for inference)."""
    if not torch.is_grad_enabled() or not (a.requires_grad or b.requires_grad):
        return _swiglu_fwd_impl(a, b)
    return FusedSwiGLUFn.apply(a, b)
