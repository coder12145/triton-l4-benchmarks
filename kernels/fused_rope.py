"""2D token-tiled fused NeoX half-rotation RoPE kernel for Q and K (supports GQA)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _rope_qk_tiled_kernel(
    q_ptr,
    k_ptr,
    q_out_ptr,
    k_out_ptr,
    cos_ptr,
    sin_ptr,
    q_sb,
    q_ss,
    q_sh,
    q_out_sb,
    q_out_ss,
    q_out_sh,
    k_sb,
    k_ss,
    k_sh,
    k_out_sb,
    k_out_ss,
    k_out_sh,
    cos_ss,
    sin_ss,
    S,
    H_q,
    H_kv,
    HALF_D,
    BLOCK_H: tl.constexpr,
    BLOCK_HALF_D: tl.constexpr,
):
    bs = tl.program_id(0).to(tl.int64)
    b = bs // S
    s = bs % S

    d_offs = tl.arange(0, BLOCK_HALF_D)
    d_mask = d_offs < HALF_D

    # Load cos/sin ONCE per token and reuse across all Q and K head tiles
    cos = tl.load(cos_ptr + s * cos_ss + d_offs, mask=d_mask, other=0.0).to(tl.float32)[None, :]
    sin = tl.load(sin_ptr + s * sin_ss + d_offs, mask=d_mask, other=0.0).to(tl.float32)[None, :]

    q_tok_in = q_ptr + b * q_sb + s * q_ss
    q_tok_out = q_out_ptr + b * q_out_sb + s * q_out_ss
    for h_start in range(0, H_q, BLOCK_H):
        h_offs = (h_start + tl.arange(0, BLOCK_H)).to(tl.int64)
        mask = (h_offs < H_q)[:, None] & d_mask[None, :]
        in_ptrs = q_tok_in + h_offs[:, None] * q_sh + d_offs[None, :]
        out_ptrs = q_tok_out + h_offs[:, None] * q_out_sh + d_offs[None, :]

        x1 = tl.load(in_ptrs, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(in_ptrs + HALF_D, mask=mask, other=0.0).to(tl.float32)
        y1 = x1 * cos - x2 * sin
        y2 = x2 * cos + x1 * sin

        tl.store(out_ptrs, y1.to(q_out_ptr.dtype.element_ty), mask=mask)
        tl.store(out_ptrs + HALF_D, y2.to(q_out_ptr.dtype.element_ty), mask=mask)

    k_tok_in = k_ptr + b * k_sb + s * k_ss
    k_tok_out = k_out_ptr + b * k_out_sb + s * k_out_ss
    for h_start in range(0, H_kv, BLOCK_H):
        h_offs = (h_start + tl.arange(0, BLOCK_H)).to(tl.int64)
        mask = (h_offs < H_kv)[:, None] & d_mask[None, :]
        in_ptrs = k_tok_in + h_offs[:, None] * k_sh + d_offs[None, :]
        out_ptrs = k_tok_out + h_offs[:, None] * k_out_sh + d_offs[None, :]

        x1 = tl.load(in_ptrs, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(in_ptrs + HALF_D, mask=mask, other=0.0).to(tl.float32)
        y1 = x1 * cos - x2 * sin
        y2 = x2 * cos + x1 * sin

        tl.store(out_ptrs, y1.to(k_out_ptr.dtype.element_ty), mask=mask)
        tl.store(out_ptrs + HALF_D, y2.to(k_out_ptr.dtype.element_ty), mask=mask)


def fused_rope_qk(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    inplace: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply NeoX half-rotation RoPE to Q (B, S, H_q, D) and K (B, S, H_kv, D) using 2D token tiling."""
    if not (q.is_cuda and k.is_cuda and cos.is_cuda and sin.is_cuda):
        raise ValueError("fused_rope_qk requires CUDA tensors.")
    if q.ndim != 4 or k.ndim != 4:
        raise ValueError(f"Expected 4D tensors (B, S, H, D); got q={q.ndim}D, k={k.ndim}D.")

    B, S, H_q, D = q.shape
    Bk, Sk, H_kv, Dk = k.shape
    if (B, S, D) != (Bk, Sk, Dk):
        raise ValueError(f"Incompatible shapes: q={tuple(q.shape)}, k={tuple(k.shape)}.")
    if D % 2 != 0:
        raise ValueError(f"Head dimension D must be even, got {D}.")
    if q.dtype != k.dtype:
        raise ValueError(f"Dtype mismatch: q={q.dtype}, k={k.dtype}.")

    half_d = D // 2
    if cos.shape[-1] == D:
        cos_h = cos[..., :half_d].contiguous()
    elif cos.shape[-1] == half_d:
        cos_h = cos.contiguous()
    else:
        raise ValueError(f"cos last dim must be {half_d} or {D}, got {cos.shape[-1]}.")

    if sin.shape[-1] == D:
        sin_h = sin[..., :half_d].contiguous()
    elif sin.shape[-1] == half_d:
        sin_h = sin.contiguous()
    else:
        raise ValueError(f"sin last dim must be {half_d} or {D}, got {sin.shape[-1]}.")

    if cos_h.shape[-2] < S or sin_h.shape[-2] < S:
        raise ValueError(f"cos/sin sequence length must be >= {S}.")

    if inplace:
        q_in = q
        k_in = k
        q_out = q
        k_out = k
    else:
        q_in = q.contiguous()
        k_in = k.contiguous()
        q_out = torch.empty_like(q_in)
        k_out = torch.empty_like(k_in)

    if B * S > 0:
        block_half_d = triton.next_power_of_2(half_d)
        num_warps = 4 if block_half_d <= 64 else 8
        _rope_qk_tiled_kernel[(B * S,)](
            q_in,
            k_in,
            q_out,
            k_out,
            cos_h,
            sin_h,
            q_in.stride(0),
            q_in.stride(1),
            q_in.stride(2),
            q_out.stride(0),
            q_out.stride(1),
            q_out.stride(2),
            k_in.stride(0),
            k_in.stride(1),
            k_in.stride(2),
            k_out.stride(0),
            k_out.stride(1),
            k_out.stride(2),
            cos_h.stride(-2),
            sin_h.stride(-2),
            S,
            H_q,
            H_kv,
            half_d,
            BLOCK_H=8,
            BLOCK_HALF_D=block_half_d,
            num_warps=num_warps,
        )

    return q_out, k_out


def rope_qk_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """PyTorch reference for NeoX half-rotation RoPE on (B, S, H, D) tensors."""
    D = q.shape[-1]
    half_d = D // 2
    cos_h = cos[..., :half_d].to(torch.float32).unsqueeze(0).unsqueeze(2)
    sin_h = sin[..., :half_d].to(torch.float32).unsqueeze(0).unsqueeze(2)

    q_f = q.to(torch.float32)
    q1, q2 = q_f[..., :half_d], q_f[..., half_d:]
    q_out = torch.cat([q1 * cos_h - q2 * sin_h, q2 * cos_h + q1 * sin_h], dim=-1).to(q.dtype)

    k_f = k.to(torch.float32)
    k1, k2 = k_f[..., :half_d], k_f[..., half_d:]
    k_out = torch.cat([k1 * cos_h - k2 * sin_h, k2 * cos_h + k1 * sin_h], dim=-1).to(k.dtype)
    return q_out, k_out
