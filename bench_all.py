"""Comprehensive v2 numerical parity, roofline, CUDA-Graph L2-cliff, Linear+CE VRAM, and Llama-3-8B block benchmark suite."""

from __future__ import annotations

import argparse
import gc
import os
from dataclasses import dataclass
from typing import Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import triton

from kernels import (
    fused_add_rmsnorm,
    fused_cross_entropy,
    fused_linear_cross_entropy,
    fused_rmsnorm,
    fused_rope_qk,
    fused_softmax,
    fused_swiglu,
    rope_qk_reference,
)


@dataclass
class GpuInfo:
    name: str
    sm_count: int
    vram_gb: float
    l2_mb: float
    dram_bw_gbs: float | None


@dataclass
class ParityResult:
    name: str
    max_err: float
    mean_err: float
    tol: float
    passed: bool


@dataclass
class BenchResult:
    label: str
    shape_desc: str
    eager_ms: float
    compile_ms: float | None
    triton_ms: float
    bytes_moved: int

    @property
    def speedup_vs_eager(self) -> float:
        return self.eager_ms / self.triton_ms if self.triton_ms > 0 else 0.0

    @property
    def compile_speedup(self) -> float | None:
        if self.compile_ms is None or self.compile_ms <= 0:
            return None
        return self.eager_ms / self.compile_ms

    @property
    def speedup_vs_compile(self) -> float | None:
        if self.compile_ms is None or self.triton_ms <= 0:
            return None
        return self.compile_ms / self.triton_ms

    @property
    def eager_gbs(self) -> float:
        return (self.bytes_moved / 1e9) / (self.eager_ms / 1e3) if self.eager_ms > 0 else 0.0

    @property
    def triton_gbs(self) -> float:
        return (self.bytes_moved / 1e9) / (self.triton_ms / 1e3) if self.triton_ms > 0 else 0.0


@dataclass
class L2CliffPoint:
    tensor_mb: float
    eager_ms: float
    triton_ms: float
    eager_gbs: float
    triton_gbs: float
    speedup: float
    used_cuda_graph: bool


@dataclass
class VramPoint:
    tokens: int
    eager_gb: float
    triton_gb: float
    triton_inplace_gb: float


@dataclass
class LinearCePoint:
    tokens: int
    eager_gb: float | None
    eager_ms: float | None
    triton_gb: float
    triton_ms: float


@dataclass
class BlockBenchResult:
    eager_ms: float
    triton_ms: float
    triton_graph_ms: float
    gemm_sdpa_ms: float


def detect_gpu() -> GpuInfo:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required to run Triton benchmarks.")
    props = torch.cuda.get_device_properties(0)
    name = props.name
    upper = name.upper()

    dram_bw = None
    for key, bw in [
        ("L4", 300.0),
        ("T4", 320.0),
        ("A100-SXM", 2039.0),
        ("A100", 1555.0),
        ("H100", 3350.0),
        ("4090", 1008.0),
        ("3090", 936.0),
    ]:
        if key in upper:
            dram_bw = bw
            break

    l2_bytes = getattr(props, "L2_cache_size", 0)
    return GpuInfo(
        name=name,
        sm_count=props.multi_processor_count,
        vram_gb=props.total_memory / (1024**3),
        l2_mb=l2_bytes / (1024**2),
        dram_bw_gbs=dram_bw,
    )


def _err_metrics(ref: torch.Tensor, got: torch.Tensor) -> tuple[float, float]:
    diff = (ref.float() - got.float()).abs()
    return float(diff.max().item()), float(diff.mean().item())


def _rms_eager(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w.float()).to(x.dtype)


def _make_llama3_layer_weights(
    D: int, FFN: int, Hq: int, Hkv: int, Dh: int, S: int, dtype: torch.dtype, device: str
) -> dict[str, torch.Tensor]:
    scale = 0.02
    angles = torch.randn(S, Dh // 2, device=device, dtype=torch.float32)
    return {
        "norm1": torch.ones(D, device=device, dtype=dtype),
        "norm2": torch.ones(D, device=device, dtype=dtype),
        "wq": torch.randn(D, Hq * Dh, device=device, dtype=dtype) * scale,
        "wk": torch.randn(D, Hkv * Dh, device=device, dtype=dtype) * scale,
        "wv": torch.randn(D, Hkv * Dh, device=device, dtype=dtype) * scale,
        "wo": torch.randn(Hq * Dh, D, device=device, dtype=dtype) * scale,
        "w_gate": torch.randn(D, FFN, device=device, dtype=dtype) * scale,
        "w_up": torch.randn(D, FFN, device=device, dtype=dtype) * scale,
        "w_down": torch.randn(FFN, D, device=device, dtype=dtype) * scale,
        "cos": torch.cos(angles).to(dtype),
        "sin": torch.sin(angles).to(dtype),
    }


def _llama3_block_eager(
    x: torch.Tensor, w: dict[str, torch.Tensor], Hq: int, Hkv: int, Dh: int, eps: float = 1e-6
) -> torch.Tensor:
    B, S, D = x.shape
    h = _rms_eager(x, w["norm1"], eps)
    q = torch.matmul(h, w["wq"]).view(B, S, Hq, Dh)
    k = torch.matmul(h, w["wk"]).view(B, S, Hkv, Dh)
    v = torch.matmul(h, w["wv"]).view(B, S, Hkv, Dh)
    q, k = rope_qk_reference(q, k, w["cos"][:S], w["sin"][:S])

    groups = Hq // Hkv
    k = k.repeat_interleave(groups, dim=2)
    v = v.repeat_interleave(groups, dim=2)
    attn = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True
    ).transpose(1, 2).contiguous().view(B, S, Hq * Dh)

    x = x + torch.matmul(attn, w["wo"])
    h2 = _rms_eager(x, w["norm2"], eps)
    ffn = F.silu(torch.matmul(h2, w["w_gate"])) * torch.matmul(h2, w["w_up"])
    return x + torch.matmul(ffn, w["w_down"])


def _llama3_block_triton(
    x: torch.Tensor, w: dict[str, torch.Tensor], Hq: int, Hkv: int, Dh: int, eps: float = 1e-6
) -> torch.Tensor:
    B, S, D = x.shape
    res = x.clone()
    h = fused_rmsnorm(res, w["norm1"], eps)
    q = torch.matmul(h, w["wq"]).view(B, S, Hq, Dh)
    k = torch.matmul(h, w["wk"]).view(B, S, Hkv, Dh)
    v = torch.matmul(h, w["wv"]).view(B, S, Hkv, Dh)
    q, k = fused_rope_qk(q, k, w["cos"][:S], w["sin"][:S], inplace=True)

    groups = Hq // Hkv
    k = k.repeat_interleave(groups, dim=2)
    v = v.repeat_interleave(groups, dim=2)
    attn = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True
    ).transpose(1, 2).contiguous().view(B, S, Hq * Dh)

    h2, res = fused_add_rmsnorm(torch.matmul(attn, w["wo"]), res, w["norm2"], eps, inplace_residual=True)
    ffn = fused_swiglu(torch.matmul(h2, w["w_gate"]), torch.matmul(h2, w["w_up"]))
    return res + torch.matmul(ffn, w["w_down"])


def _llama3_block_gemm_sdpa_only(
    x: torch.Tensor, w: dict[str, torch.Tensor], Hq: int, Hkv: int, Dh: int
) -> torch.Tensor:
    B, S, D = x.shape
    q = torch.matmul(x, w["wq"]).view(B, S, Hq, Dh)
    k = torch.matmul(x, w["wk"]).view(B, S, Hkv, Dh)
    v = torch.matmul(x, w["wv"]).view(B, S, Hkv, Dh)
    groups = Hq // Hkv
    k = k.repeat_interleave(groups, dim=2)
    v = v.repeat_interleave(groups, dim=2)
    attn = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True
    ).transpose(1, 2).contiguous().view(B, S, Hq * Dh)
    o = torch.matmul(attn, w["wo"])
    g = torch.matmul(o, w["w_gate"])
    _ = torch.matmul(o, w["w_up"])
    return torch.matmul(g, w["w_down"])


def run_parity_suite(dtype: torch.dtype) -> list[ParityResult]:
    device = "cuda"
    torch.manual_seed(42)
    is_bf16 = dtype == torch.bfloat16
    results: list[ParityResult] = []

    def check(name: str, ref: torch.Tensor, got: torch.Tensor, tol: float) -> None:
        max_e, mean_e = _err_metrics(ref, got)
        results.append(ParityResult(name, max_e, mean_e, tol, max_e <= tol))

    # 1. SwiGLU Fwd + Bwd
    a_ref = torch.randn(1024, 2048, device=device, dtype=dtype, requires_grad=True)
    b_ref = torch.randn(1024, 2048, device=device, dtype=dtype, requires_grad=True)
    dy = torch.randn(1024, 2048, device=device, dtype=dtype)
    y_ref = F.silu(a_ref) * b_ref
    y_ref.backward(dy)

    a_tri = a_ref.detach().clone().requires_grad_(True)
    b_tri = b_ref.detach().clone().requires_grad_(True)
    y_tri = fused_swiglu(a_tri, b_tri)
    y_tri.backward(dy)

    tol_act = 8e-2 if is_bf16 else 1.5e-2
    check("SwiGLU Fwd", y_ref, y_tri, tol_act)
    check("SwiGLU Bwd (da)", a_ref.grad, a_tri.grad, tol_act)
    check("SwiGLU Bwd (db)", b_ref.grad, b_tri.grad, tol_act)

    # 2. RMSNorm Fwd + Bwd
    eps = 1e-6
    x_ref = torch.randn(512, 4096, device=device, dtype=dtype, requires_grad=True)
    w_ref = torch.randn(4096, device=device, dtype=dtype, requires_grad=True)
    dy_rms = torch.randn(512, 4096, device=device, dtype=dtype)

    y_rms_ref = _rms_eager(x_ref, w_ref, eps)
    y_rms_ref.backward(dy_rms)

    x_tri = x_ref.detach().clone().requires_grad_(True)
    w_tri = w_ref.detach().clone().requires_grad_(True)
    y_rms_tri = fused_rmsnorm(x_tri, w_tri, eps=eps)
    y_rms_tri.backward(dy_rms)

    tol_rms = 8e-2 if is_bf16 else 1.5e-2
    tol_dw = 0.5 if is_bf16 else 0.1
    check("RMSNorm Fwd", y_rms_ref, y_rms_tri, tol_rms)
    check("RMSNorm Bwd (dx)", x_ref.grad, x_tri.grad, tol_rms)
    check("RMSNorm Bwd (dw)", w_ref.grad, w_tri.grad, tol_dw)

    # 3. Fused Add + RMSNorm (out-of-place & inplace_residual=True)
    xr = torch.randn(512, 4096, device=device, dtype=dtype)
    res = torch.randn(512, 4096, device=device, dtype=dtype)
    w_ar = torch.randn(4096, device=device, dtype=dtype)
    h_ref = xr.float() + res.float()
    y_ar_ref = (h_ref * torch.rsqrt(h_ref.pow(2).mean(-1, keepdim=True) + eps) * w_ar.float()).to(dtype)

    y_ar_tri, h_tri = fused_add_rmsnorm(xr, res, w_ar, eps=eps, inplace_residual=False)
    check("Add+RMSNorm (y)", y_ar_ref, y_ar_tri, tol_rms)
    check("Add+RMSNorm (residual)", h_ref.to(dtype), h_tri, tol_act)

    res_ip = res.clone()
    y_ip, h_ip = fused_add_rmsnorm(xr, res_ip, w_ar, eps=eps, inplace_residual=True)
    check("Add+RMSNorm (inplace y)", y_ar_ref, y_ip, tol_rms)
    check("Add+RMSNorm (inplace res)", h_ref.to(dtype), h_ip, tol_act)

    # 4. Softmax (SRAM + Online Tiled)
    x_sm1 = torch.randn(1024, 4096, device=device, dtype=dtype)
    check("Softmax SRAM (N=4096)", F.softmax(x_sm1.float(), dim=-1).to(dtype), fused_softmax(x_sm1), 5e-3 if not is_bf16 else 1e-2)
    x_sm2 = torch.randn(256, 16384, device=device, dtype=dtype)
    check("Softmax Online (N=16384)", F.softmax(x_sm2.float(), dim=-1).to(dtype), fused_softmax(x_sm2), 5e-3 if not is_bf16 else 1e-2)

    # 5. RoPE Q+K (2D Token-Tiled GQA)
    B, S, Hq, Hkv, D = 4, 1024, 32, 8, 128
    q = torch.randn(B, S, Hq, D, device=device, dtype=dtype)
    k = torch.randn(B, S, Hkv, D, device=device, dtype=dtype)
    angles = torch.randn(S, D // 2, device=device, dtype=torch.float32)
    cos = torch.cos(angles).to(dtype)
    sin = torch.sin(angles).to(dtype)
    qr, kr = rope_qk_reference(q, k, cos, sin)
    qt, kt = fused_rope_qk(q, k, cos, sin)
    tol_rope = 5e-2 if is_bf16 else 1e-2
    check("RoPE Q (2D-Tiled GQA)", qr, qt, tol_rope)
    check("RoPE K (2D-Tiled GQA)", kr, kt, tol_rope)

    # 6. Standalone Fused Cross-Entropy (Fwd + Bwd)
    M, V = 1024, 32000
    logits_ref = torch.randn(M, V, device=device, dtype=dtype, requires_grad=True)
    targets = torch.randint(0, V, (M,), device=device, dtype=torch.long)
    targets[torch.rand(M, device=device) < 0.1] = -100

    loss_ref = F.cross_entropy(logits_ref.float(), targets, ignore_index=-100)
    loss_ref.backward()

    logits_tri = logits_ref.detach().clone().requires_grad_(True)
    loss_tri = fused_cross_entropy(logits_tri, targets, ignore_index=-100, inplace=False)
    loss_tri.backward()

    check("Cross-Entropy Fwd", loss_ref, loss_tri, 5e-2 if is_bf16 else 1e-2)
    check("Cross-Entropy Bwd", logits_ref.grad, logits_tri.grad, 5e-3 if not is_bf16 else 1e-2)

    # 7. Chunked Fused Linear + Cross-Entropy (Fwd + dH + dW)
    Ml, Dl, Vl = 512, 1024, 32000
    H_ref = (torch.randn(Ml, Dl, device=device, dtype=dtype) * 0.25).requires_grad_(True)
    W_ref = (torch.randn(Vl, Dl, device=device, dtype=dtype) * 0.25).requires_grad_(True)
    t_lin = torch.randint(0, Vl, (Ml,), device=device, dtype=torch.long)
    t_lin[torch.rand(Ml, device=device) < 0.1] = -100

    loss_lref = F.cross_entropy(F.linear(H_ref, W_ref).float(), t_lin, ignore_index=-100)
    loss_lref.backward()

    H_tri = H_ref.detach().clone().requires_grad_(True)
    W_tri = W_ref.detach().clone().requires_grad_(True)
    loss_ltri = fused_linear_cross_entropy(H_tri, W_tri, t_lin, ignore_index=-100, chunk_size=128)
    loss_ltri.backward()

    check("Linear+CE Fwd (loss)", loss_lref, loss_ltri, 5e-2 if is_bf16 else 1.5e-2)
    check("Linear+CE Bwd (dH)", H_ref.grad, H_tri.grad, 3e-2 if is_bf16 else 1e-2)
    check("Linear+CE Bwd (dW)", W_ref.grad, W_tri.grad, 3e-2 if is_bf16 else 1e-2)

    # 8. End-to-End Llama-3-8B Block Parity
    with torch.no_grad():
        bw = _make_llama3_layer_weights(4096, 14336, 32, 8, 128, 512, dtype, device)
        bx = torch.randn(1, 512, 4096, device=device, dtype=dtype)
        out_eager = _llama3_block_eager(bx, bw, 32, 8, 128, eps)
        out_triton = _llama3_block_triton(bx, bw, 32, 8, 128, eps)
        check("Llama-3-8B Block E2E", out_eager, out_triton, 5e-2 if is_bf16 else 2e-2)
        del bw, bx, out_eager, out_triton

    return results


def _bench_fn(fn: Callable[[], object], warmup: int = 25, rep: int = 100) -> float:
    return float(triton.testing.do_bench(fn, warmup=warmup, rep=rep))


def _try_compile_bench(fn: Callable[[], object], skip_compile: bool) -> float | None:
    if skip_compile:
        return None
    try:
        if hasattr(torch, "_dynamo"):
            torch._dynamo.reset()
        compiled = torch.compile(fn)
        for _ in range(3):
            compiled()
        torch.cuda.synchronize()
        return _bench_fn(compiled, warmup=20, rep=80)
    except Exception as exc:
        print(f"  [WARN] torch.compile skipped ({type(exc).__name__}: {exc})")
        return None


def _hot_l2_time_ms(fn: Callable[[], object], warmup: int = 20, iters: int = 100) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def _cuda_graph_time_ms(
    fn: Callable[[], object], replays: int = 20, warmup: int = 5, iters: int = 30
) -> tuple[float, bool]:
    try:
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                fn()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            for _ in range(replays):
                fn()
        torch.cuda.synchronize()

        for _ in range(warmup):
            g.replay()
        torch.cuda.synchronize()

        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            g.replay()
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) / (replays * iters), True
    except Exception as exc:
        print(f"  [WARN] CUDA Graph fallback ({type(exc).__name__}: {exc})")
        return _hot_l2_time_ms(fn), False


def run_roofline_suite(dtype: torch.dtype, skip_compile: bool) -> list[BenchResult]:
    device = "cuda"
    elem_bytes = torch.tensor([], dtype=dtype).element_size()
    results: list[BenchResult] = []

    with torch.no_grad():
        # 1. SwiGLU Fwd (Llama-3-8B FFN)
        M, I = 4096, 14336
        a = torch.randn(M, I, device=device, dtype=dtype)
        b = torch.randn(M, I, device=device, dtype=dtype)
        def swiglu_eager(): return F.silu(a) * b
        def swiglu_triton(): return fused_swiglu(a, b)
        results.append(BenchResult(
            "SwiGLU Fwd", f"({M}, {I})",
            _bench_fn(swiglu_eager),
            _try_compile_bench(swiglu_eager, skip_compile),
            _bench_fn(swiglu_triton),
            3 * M * I * elem_bytes,
        ))

    # 2. SwiGLU Fwd+Bwd
    Mt, It = 2048, 14336
    at = torch.randn(Mt, It, device=device, dtype=dtype, requires_grad=True)
    bt = torch.randn(Mt, It, device=device, dtype=dtype, requires_grad=True)
    dy = torch.randn(Mt, It, device=device, dtype=dtype)
    def swiglu_fb_eager():
        at.grad = None; bt.grad = None
        (F.silu(at) * bt).backward(dy)
    def swiglu_fb_triton():
        at.grad = None; bt.grad = None
        fused_swiglu(at, bt).backward(dy)
    results.append(BenchResult(
        "SwiGLU Fwd+Bwd", f"({Mt}, {It})",
        _bench_fn(swiglu_fb_eager, warmup=15, rep=60),
        None,
        _bench_fn(swiglu_fb_triton, warmup=15, rep=60),
        8 * Mt * It * elem_bytes,
    ))

    with torch.no_grad():
        # 3. RMSNorm Fwd
        Mr, Nr = 4096, 4096
        xr = torch.randn(Mr, Nr, device=device, dtype=dtype)
        wr = torch.randn(Nr, device=device, dtype=dtype)
        eps = 1e-6
        def rms_eager(): return _rms_eager(xr, wr, eps)
        def rms_triton(): return fused_rmsnorm(xr, wr, eps=eps)
        results.append(BenchResult(
            "RMSNorm Fwd", f"({Mr}, {Nr})",
            _bench_fn(rms_eager),
            _try_compile_bench(rms_eager, skip_compile),
            _bench_fn(rms_triton),
            (2 * Mr * Nr + Nr) * elem_bytes,
        ))

        # 4. Add + RMSNorm (out-of-place)
        res = torch.randn(Mr, Nr, device=device, dtype=dtype)
        def add_rms_eager():
            h = xr + res
            return _rms_eager(h, wr, eps), h
        def add_rms_triton(): return fused_add_rmsnorm(xr, res, wr, eps=eps, inplace_residual=False)
        results.append(BenchResult(
            "Add + RMSNorm", f"({Mr}, {Nr})",
            _bench_fn(add_rms_eager),
            _try_compile_bench(add_rms_eager, skip_compile),
            _bench_fn(add_rms_triton),
            (4 * Mr * Nr + Nr) * elem_bytes,
        ))

        # 5. Add + RMSNorm (inplace residual — 2R+1W)
        res_ip = res.clone()
        def add_rms_ip_triton(): return fused_add_rmsnorm(xr, res_ip, wr, eps=eps, inplace_residual=True)
        results.append(BenchResult(
            "Add+RMS (inplace)", f"({Mr}, {Nr})",
            _bench_fn(add_rms_eager),
            None,
            _bench_fn(add_rms_ip_triton),
            (3 * Mr * Nr + Nr) * elem_bytes,
        ))

        # 6. Row Softmax
        Ms, Ns = 4096, 4096
        xs = torch.randn(Ms, Ns, device=device, dtype=dtype)
        def sm_eager(): return F.softmax(xs, dim=-1)
        def sm_triton(): return fused_softmax(xs)
        results.append(BenchResult(
            "Row Softmax", f"({Ms}, {Ns})",
            _bench_fn(sm_eager),
            _try_compile_bench(sm_eager, skip_compile),
            _bench_fn(sm_triton),
            2 * Ms * Ns * elem_bytes,
        ))

        # 7. RoPE Q+K (2D Token-Tiled GQA)
        B, S, Hq, Hkv, D = 4, 1024, 32, 8, 128
        q = torch.randn(B, S, Hq, D, device=device, dtype=dtype)
        k = torch.randn(B, S, Hkv, D, device=device, dtype=dtype)
        angles = torch.randn(S, D // 2, device=device, dtype=torch.float32)
        cos = torch.cos(angles).to(dtype)
        sin = torch.sin(angles).to(dtype)
        def rope_eager(): return rope_qk_reference(q, k, cos, sin)
        def rope_triton(): return fused_rope_qk(q, k, cos, sin)
        rope_bytes = 2 * (q.numel() + k.numel()) * elem_bytes + 2 * cos.numel() * elem_bytes
        results.append(BenchResult(
            "RoPE Q+K (GQA)", f"({B},{S},{Hq}/{Hkv},{D})",
            _bench_fn(rope_eager),
            _try_compile_bench(rope_eager, skip_compile),
            _bench_fn(rope_triton),
            rope_bytes,
        ))

        # 8. Cross-Entropy Fwd (Llama-3 128K vocab)
        Mc, Vc = 2048, 128256
        logits = torch.randn(Mc, Vc, device=device, dtype=dtype)
        targets = torch.randint(0, Vc, (Mc,), device=device, dtype=torch.long)
        def ce_eager(): return F.cross_entropy(logits.float(), targets)
        def ce_triton(): return fused_cross_entropy(logits, targets)
        results.append(BenchResult(
            "Cross-Entropy Fwd", f"({Mc}, {Vc})",
            _bench_fn(ce_eager, warmup=15, rep=60),
            None,
            _bench_fn(ce_triton, warmup=15, rep=60),
            Mc * Vc * elem_bytes + Mc * 8,
        ))

    return results


def run_l2_cliff_sweep(dtype: torch.dtype) -> list[L2CliffPoint]:
    device = "cuda"
    elem_bytes = torch.tensor([], dtype=dtype).element_size()
    targets_mb = [2.0, 4.0, 8.0, 12.0, 15.73, 20.0, 28.0, 36.0]
    points: list[L2CliffPoint] = []

    with torch.no_grad():
        for mb in targets_mb:
            n_elems = int((mb * 1024 * 1024) / elem_bytes)
            n_elems = (n_elems // 1024) * 1024
            actual_mb = (n_elems * elem_bytes) / (1024 * 1024)

            a = torch.randn(n_elems, device=device, dtype=dtype)
            b = torch.randn(n_elems, device=device, dtype=dtype)

            e_ms, ok_e = _cuda_graph_time_ms(lambda: F.silu(a) * b)
            t_ms, ok_t = _cuda_graph_time_ms(lambda: fused_swiglu(a, b))

            bytes_min = 3 * n_elems * elem_bytes
            e_gbs = (bytes_min / 1e9) / (e_ms / 1e3)
            t_gbs = (bytes_min / 1e9) / (t_ms / 1e3)
            points.append(L2CliffPoint(actual_mb, e_ms, t_ms, e_gbs, t_gbs, e_ms / t_ms, ok_e and ok_t))

    return points


def run_vram_benchmark(dtype: torch.dtype) -> list[VramPoint]:
    device = "cuda"
    V = 128256
    token_counts = [1024, 2048, 4096]
    points: list[VramPoint] = []

    def measure_extra_gb(M: int, mode: str) -> float:
        gc.collect()
        torch.cuda.empty_cache()
        logits = torch.randn(M, V, device=device, dtype=dtype, requires_grad=True)
        targets = torch.randint(0, V, (M,), device=device, dtype=torch.long)
        base_bytes = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()

        if mode == "eager":
            loss = F.cross_entropy(logits.float(), targets)
            loss.backward()
        elif mode == "triton":
            loss = fused_cross_entropy(logits, targets, inplace=False)
            loss.backward()
        elif mode == "triton_inplace":
            loss = fused_cross_entropy(logits, targets, inplace=True)
            loss.backward()

        torch.cuda.synchronize()
        extra_gb = max(torch.cuda.max_memory_allocated() - base_bytes, 0) / (1024**3)
        del logits, targets, loss
        gc.collect()
        torch.cuda.empty_cache()
        return extra_gb

    for M in token_counts:
        points.append(VramPoint(
            M,
            measure_extra_gb(M, "eager"),
            measure_extra_gb(M, "triton"),
            measure_extra_gb(M, "triton_inplace"),
        ))
    return points


def run_linear_ce_benchmark(dtype: torch.dtype) -> list[LinearCePoint]:
    device = "cuda"
    D, V = 4096, 128256
    token_counts = [1024, 2048, 4096]
    points: list[LinearCePoint] = []

    def measure(M: int, use_triton: bool) -> tuple[float | None, float | None]:
        gc.collect()
        torch.cuda.empty_cache()
        try:
            H = torch.randn(M, D, device=device, dtype=dtype, requires_grad=True)
            W = torch.randn(V, D, device=device, dtype=dtype, requires_grad=True)
            T = torch.randint(0, V, (M,), device=device, dtype=torch.long)
            base_bytes = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()

            def step():
                H.grad = None; W.grad = None
                if use_triton:
                    loss = fused_linear_cross_entropy(H, W, T, chunk_size=512)
                else:
                    loss = F.cross_entropy(F.linear(H, W).float(), T)
                loss.backward()

            step()
            torch.cuda.synchronize()
            extra_gb = max(torch.cuda.max_memory_allocated() - base_bytes, 0) / (1024**3)
            ms = _bench_fn(step, warmup=5, rep=20)

            del H, W, T
            gc.collect()
            torch.cuda.empty_cache()
            return extra_gb, ms
        except torch.cuda.OutOfMemoryError:
            gc.collect()
            torch.cuda.empty_cache()
            return None, None

    for M in token_counts:
        e_gb, e_ms = measure(M, use_triton=False)
        t_gb, t_ms = measure(M, use_triton=True)
        points.append(LinearCePoint(M, e_gb, e_ms, t_gb or 0.0, t_ms or 0.0))
    return points


def run_llama3_block_benchmark(dtype: torch.dtype) -> BlockBenchResult:
    device = "cuda"
    B, S, D, FFN, Hq, Hkv, Dh = 2, 1024, 4096, 14336, 32, 8, 128
    with torch.no_grad():
        w = _make_llama3_layer_weights(D, FFN, Hq, Hkv, Dh, S, dtype, device)
        x = torch.randn(B, S, D, device=device, dtype=dtype)

        eager_ms = _bench_fn(lambda: _llama3_block_eager(x, w, Hq, Hkv, Dh), warmup=15, rep=50)
        triton_ms = _bench_fn(lambda: _llama3_block_triton(x, w, Hq, Hkv, Dh), warmup=15, rep=50)
        graph_ms, _ = _cuda_graph_time_ms(
            lambda: _llama3_block_triton(x, w, Hq, Hkv, Dh), replays=10, warmup=5, iters=20
        )
        gemm_sdpa_ms = _bench_fn(lambda: _llama3_block_gemm_sdpa_only(x, w, Hq, Hkv, Dh), warmup=15, rep=50)
    return BlockBenchResult(eager_ms, triton_ms, graph_ms, gemm_sdpa_ms)


def print_markdown_tables(
    gpu: GpuInfo,
    dtype_name: str,
    bench_results: list[BenchResult],
    l2_points: list[L2CliffPoint],
    vram_points: list[VramPoint],
    lce_points: list[LinearCePoint],
    block_res: BlockBenchResult,
) -> None:
    print("\n" + "=" * 92)
    print("READY-TO-PASTE GITHUB MARKDOWN TABLES (v2)")
    print("=" * 92)
    bw_str = f"{gpu.dram_bw_gbs:.0f} GB/s" if gpu.dram_bw_gbs else "Unknown"

    print(f"\n### 1. Roofline Benchmark — `{gpu.name}` ({dtype_name.upper()}, L2={gpu.l2_mb:.0f} MB, DRAM={bw_str})\n")
    print("| Kernel | Shape | Eager (ms) | `torch.compile` (ms) | Fused Triton (ms) | Speedup vs Eager | Speedup vs compile | Eff. GB/s (Triton) | % DRAM Roofline |")
    print("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in bench_results:
        c_ms = f"{r.compile_ms:.4f}" if r.compile_ms is not None else "—"
        s_comp = f"{r.speedup_vs_compile:.2f}×" if r.speedup_vs_compile is not None else "—"
        roof = f"{(r.triton_gbs / gpu.dram_bw_gbs) * 100:.1f}%" if gpu.dram_bw_gbs else "—"
        print(
            f"| {r.label} | `{r.shape_desc}` | {r.eager_ms:.4f} | {c_ms} | **{r.triton_ms:.4f}** "
            f"| **{r.speedup_vs_eager:.2f}×** | {s_comp} | {r.triton_gbs:.1f} | {roof} |"
        )

    cg_note = "CUDA Graph" if all(p.used_cuda_graph for p in l2_points) else "Hot-L2 Events"
    print(f"\n### 2. L2-Cache Working-Set Cliff (SwiGLU, {cg_note}, `{gpu.name}`)\n")
    print("| Per-Tensor (MB) | Eager 4× Set (MB) | Triton 3× Set (MB) | Eager (ms) | Triton (ms) | Speedup | Triton Eff. GB/s |")
    print("| :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for p in l2_points:
        print(
            f"| {p.tensor_mb:.2f} | {4*p.tensor_mb:.1f} | {3*p.tensor_mb:.1f} "
            f"| {p.eager_ms:.4f} | **{p.triton_ms:.4f}** | **{p.speedup:.2f}×** | {p.triton_gbs:.1f} |"
        )

    print(f"\n### 3. Standalone 128K-Vocab Cross-Entropy Peak Extra VRAM (`V = 128,256`, `{dtype_name.upper()}`)\n")
    print("| Tokens (M) | Eager FP32 Softmax (GB) | Triton (GB) | Triton `inplace=True` (GB) | VRAM Saved (inplace) |")
    print("| :---: | :---: | :---: | :---: | :---: |")
    for vp in vram_points:
        saved = ((vp.eager_gb - vp.triton_inplace_gb) / vp.eager_gb * 100.0) if vp.eager_gb > 0 else 0.0
        print(f"| {vp.tokens} | {vp.eager_gb:.2f} | {vp.triton_gb:.2f} | **{vp.triton_inplace_gb:.2f}** | **{saved:.1f}%** |")

    print(f"\n### 4. Fused Chunked Linear + Cross-Entropy (`H @ W.T + CE`, Fwd+Bwd, `D=4096, V=128,256`)\n")
    print("| Tokens (M) | Eager VRAM (GB) | Triton VRAM (GB) | VRAM Saved | Eager (ms) | Triton (ms) | Speedup |")
    print("| :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for lp in lce_points:
        if lp.eager_gb is None or lp.eager_ms is None:
            print(f"| {lp.tokens} | **OOM** | **{lp.triton_gb:.2f}** | **Fits!** | OOM | **{lp.triton_ms:.1f}** | — |")
        else:
            saved = ((lp.eager_gb - lp.triton_gb) / lp.eager_gb * 100.0) if lp.eager_gb > 0 else 0.0
            spd = lp.eager_ms / lp.triton_ms if lp.triton_ms > 0 else 0.0
            print(
                f"| {lp.tokens} | {lp.eager_gb:.2f} | **{lp.triton_gb:.2f}** | **{saved:.1f}%** "
                f"| {lp.eager_ms:.1f} | **{lp.triton_ms:.1f}** | **{spd:.2f}×** |"
            )

    eager_non_gemm = max(block_res.eager_ms - block_res.gemm_sdpa_ms, 1e-6)
    tri_non_gemm = max(block_res.triton_ms - block_res.gemm_sdpa_ms, 1e-6)
    non_gemm_spd = eager_non_gemm / tri_non_gemm
    print(f"\n### 5. End-to-End Llama-3-8B Decoder Layer (`B=2, S=1024`, `{dtype_name.upper()}`)\n")
    print("| Configuration | Latency (ms) | Speedup vs Eager | Non-GEMM Overhead (ms) |")
    print("| :--- | :---: | :---: | :---: |")
    print(f"| Eager PyTorch Layer | {block_res.eager_ms:.3f} | 1.00× | {eager_non_gemm:.3f} |")
    print(f"| **Fused Triton Layer** | **{block_res.triton_ms:.3f}** | **{block_res.eager_ms / block_res.triton_ms:.2f}×** | **{tri_non_gemm:.3f} ({non_gemm_spd:.2f}× lower)** |")
    print(f"| **Fused Triton + CUDA Graph** | **{block_res.triton_graph_ms:.3f}** | **{block_res.eager_ms / block_res.triton_graph_ms:.2f}×** | — |")
    print(f"| *GEMM + SDPA Floor Only* | *{block_res.gemm_sdpa_ms:.3f}* | — | *0.000* |")
    print()


def plot_results(
    save_path: str,
    gpu: GpuInfo,
    dtype_name: str,
    bench_results: list[BenchResult],
    l2_points: list[L2CliffPoint],
    vram_points: list[VramPoint],
    lce_points: list[LinearCePoint],
    block_res: BlockBenchResult,
) -> None:
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

    bg = "#0d1117"
    panel = "#161b22"
    fg = "#e6edf3"
    muted = "#8b949e"
    grid_c = "#21262d"
    c_eager = "#f85149"
    c_comp = "#d29922"
    c_triton = "#3fb950"
    c_accent = "#58a6ff"

    plt.rcParams.update({
        "figure.facecolor": bg,
        "axes.facecolor": panel,
        "axes.edgecolor": "#30363d",
        "axes.labelcolor": fg,
        "text.color": fg,
        "xtick.color": muted,
        "ytick.color": muted,
        "grid.color": grid_c,
        "font.size": 8.5,
    })

    fig, axes = plt.subplots(2, 3, figsize=(17, 9.8), dpi=180)
    fig.suptitle(
        f"Triton Fused LLM Kernels v2 — {gpu.name} ({dtype_name.upper()}, {gpu.l2_mb:.0f} MB L2)",
        fontsize=14,
        fontweight="bold",
        color=fg,
        y=0.98,
    )

    labels = [r.label for r in bench_results]
    x = np.arange(len(labels))
    w = 0.36

    # (0, 0) Cold-L2 Speedup vs Eager
    ax = axes[0, 0]
    comp_vals = [r.compile_speedup if r.compile_speedup is not None else 0.0 for r in bench_results]
    tri_vals = [r.speedup_vs_eager for r in bench_results]
    ax.bar(x - w / 2, comp_vals, width=w, color=c_comp, label="torch.compile vs Eager", zorder=3)
    bars_t = ax.bar(x + w / 2, tri_vals, width=w, color=c_triton, label="Fused Triton vs Eager", zorder=3)
    ax.axhline(1.0, color=muted, linestyle="--", linewidth=1, zorder=2)
    for bar in bars_t:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.1, f"{h:.2f}×", ha="center", va="bottom", fontsize=6.8, color=c_triton, fontweight="bold")
    ax.set_title("Cold-L2 Speedup vs Eager PyTorch", fontweight="bold", pad=8)
    ax.set_ylabel("Speedup (×)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=24, ha="right", fontsize=7.5)
    ax.grid(axis="y", zorder=0)
    ax.legend(facecolor=panel, edgecolor="#30363d", fontsize=7.2)

    # (0, 1) Effective Bandwidth vs Roofline
    ax = axes[0, 1]
    ax.bar(x - w / 2, [r.eager_gbs for r in bench_results], width=w, color=c_eager, label="Eager PyTorch", zorder=3)
    ax.bar(x + w / 2, [r.triton_gbs for r in bench_results], width=w, color=c_accent, label="Fused Triton", zorder=3)
    if gpu.dram_bw_gbs:
        ax.axhline(gpu.dram_bw_gbs, color=c_comp, linestyle="--", linewidth=1.4, label=f"DRAM Roofline ({gpu.dram_bw_gbs:.0f} GB/s)", zorder=4)
    ax.set_title("Effective Bandwidth (Cold-L2)", fontweight="bold", pad=8)
    ax.set_ylabel("Effective GB/s")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=24, ha="right", fontsize=7.5)
    ax.grid(axis="y", zorder=0)
    ax.legend(facecolor=panel, edgecolor="#30363d", fontsize=7.2)

    # (0, 2) End-to-End Llama-3-8B Decoder Layer
    ax = axes[0, 2]
    b_labels = ["Eager\nLayer", "Fused\nTriton", "Triton +\nCUDA Graph", "GEMM+SDPA\nFloor"]
    b_vals = [block_res.eager_ms, block_res.triton_ms, block_res.triton_graph_ms, block_res.gemm_sdpa_ms]
    b_cols = [c_eager, c_accent, c_triton, c_comp]
    bars_b = ax.bar(np.arange(len(b_labels)), b_vals, width=0.58, color=b_cols, zorder=3)
    for bar, val in zip(bars_b, b_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, val + max(b_vals) * 0.02, f"{val:.2f} ms", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=fg)
    ax.set_title("Llama-3-8B Layer E2E (B=2, S=1024)", fontweight="bold", pad=8)
    ax.set_ylabel("Latency (ms, Lower is Better)")
    ax.set_xticks(np.arange(len(b_labels)))
    ax.set_xticklabels(b_labels, fontsize=8)
    ax.grid(axis="y", zorder=0)

    # (1, 0) CUDA-Graph L2-Cache Working-Set Cliff
    ax = axes[1, 0]
    mbs = [p.tensor_mb for p in l2_points]
    ax.plot(mbs, [p.triton_gbs for p in l2_points], marker="o", linewidth=2.2, color=c_triton, label="Fused Triton (3× tensors)", zorder=4)
    ax.plot(mbs, [p.eager_gbs for p in l2_points], marker="s", linewidth=2.0, color=c_eager, label="Eager PyTorch (4× tensors)", zorder=3)
    if gpu.l2_mb > 0:
        ax.axvline(gpu.l2_mb / 4.0, color=c_eager, linestyle=":", linewidth=1.2, label=f"L2/4 ({gpu.l2_mb/4:.0f} MB)")
        ax.axvline(gpu.l2_mb / 3.0, color=c_triton, linestyle=":", linewidth=1.2, label=f"L2/3 ({gpu.l2_mb/3:.0f} MB)")
    if gpu.dram_bw_gbs:
        ax.axhline(gpu.dram_bw_gbs, color=c_comp, linestyle="--", linewidth=1.1, alpha=0.8)
    cliff_tag = "CUDA Graph" if all(p.used_cuda_graph for p in l2_points) else "Hot-L2"
    ax.set_title(f"L2-Cache Cliff (SwiGLU, {cliff_tag})", fontweight="bold", pad=8)
    ax.set_xlabel("Per-Tensor Size (MB)")
    ax.set_ylabel("Effective GB/s")
    ax.grid(True, zorder=0)
    ax.legend(facecolor=panel, edgecolor="#30363d", fontsize=7.0)

    # (1, 1) Standalone 128K-Vocab CE Peak Extra VRAM
    ax = axes[1, 1]
    t_labels = [f"M={vp.tokens}" for vp in vram_points]
    xv = np.arange(len(t_labels))
    wv = 0.25
    b1 = ax.bar(xv - wv, [vp.eager_gb for vp in vram_points], width=wv, color=c_eager, label="Eager FP32", zorder=3)
    ax.bar(xv, [vp.triton_gb for vp in vram_points], width=wv, color=c_accent, label="Triton", zorder=3)
    b3 = ax.bar(xv + wv, [vp.triton_inplace_gb for vp in vram_points], width=wv, color=c_triton, label="Triton inplace", zorder=3)
    for bar in list(b1) + list(b3):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.08, f"{h:.2f}", ha="center", va="bottom", fontsize=7.0, color=fg)
    ax.set_title("Standalone 128K-Vocab CE Extra VRAM", fontweight="bold", pad=8)
    ax.set_xlabel("Batch Tokens (V = 128,256)")
    ax.set_ylabel("Peak Extra VRAM (GB)")
    ax.set_xticks(xv)
    ax.set_xticklabels(t_labels)
    ax.grid(axis="y", zorder=0)
    ax.legend(facecolor=panel, edgecolor="#30363d", fontsize=7.2)

    # (1, 2) Chunked Fused Linear + CE Peak Extra VRAM
    ax = axes[1, 2]
    l_labels = [f"M={lp.tokens}" for lp in lce_points]
    xl = np.arange(len(l_labels))
    wl = 0.34
    e_lce = [lp.eager_gb if lp.eager_gb is not None else 0.0 for lp in lce_points]
    t_lce = [lp.triton_gb for lp in lce_points]
    bl1 = ax.bar(xl - wl / 2, e_lce, width=wl, color=c_eager, label="Eager Linear + CE", zorder=3)
    bl2 = ax.bar(xl + wl / 2, t_lce, width=wl, color=c_triton, label="Chunked Triton Linear+CE", zorder=3)
    for bar, lp in zip(bl1, lce_points):
        lbl = "OOM" if lp.eager_gb is None else f"{lp.eager_gb:.2f}"
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.15, lbl, ha="center", va="bottom", fontsize=7.0, color=c_eager if lp.eager_gb is None else fg, fontweight="bold")
    for bar, val in zip(bl2, t_lce):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.15, f"{val:.2f}", ha="center", va="bottom", fontsize=7.0, color=c_triton, fontweight="bold")
    ax.set_title("Chunked Linear + CE Extra VRAM (Fwd+Bwd)", fontweight="bold", pad=8)
    ax.set_xlabel("Batch Tokens (D=4096, V=128,256)")
    ax.set_ylabel("Peak Extra VRAM (GB)")
    ax.set_xticks(xl)
    ax.set_xticklabels(l_labels)
    ax.grid(axis="y", zorder=0)
    ax.legend(facecolor=panel, edgecolor="#30363d", fontsize=7.2)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(save_path, facecolor=bg)
    plt.close(fig)
    print(f"[PLOT] Saved 2x3 v2 benchmark chart to {save_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Triton Fused LLM Kernel Benchmarks v2")
    parser.add_argument("--dtype", choices=["fp16", "bf16"], default="fp16")
    parser.add_argument("--save-plot", default="assets/benchmark_l4.png")
    parser.add_argument("--skip-compile", action="store_true")
    args = parser.parse_args()

    dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    gpu = detect_gpu()
    print("=" * 92)
    print(f"GPU: {gpu.name} | SMs: {gpu.sm_count} | VRAM: {gpu.vram_gb:.1f} GB | L2: {gpu.l2_mb:.0f} MB | PyTorch: {torch.__version__} | Triton: {triton.__version__}")
    print("=" * 92)

    print("\n[1/5] Running Numerical Parity & Backward Gradcheck Suite (v2)...")
    parity = run_parity_suite(dtype)
    print(f"{'Kernel Check':<28} | {'Max |Err|':>10} | {'Mean |Err|':>10} | {'Tol':>8} | Status")
    print("-" * 74)
    all_ok = True
    for p in parity:
        status = "PASS" if p.passed else "FAIL"
        all_ok = all_ok and p.passed
        print(f"{p.name:<28} | {p.max_err:>10.3e} | {p.mean_err:>10.3e} | {p.tol:>8.1e} | {status}")
    if not all_ok:
        raise RuntimeError("One or more numerical parity gates failed!")

    print("\n[2/5] Running Llama-3-8B Cold-L2 Roofline Benchmark...")
    bench_results = run_roofline_suite(dtype, skip_compile=args.skip_compile)

    print("\n[3/5] Running CUDA-Graph L2-Cache Working-Set Cliff Sweep (SwiGLU)...")
    l2_points = run_l2_cliff_sweep(dtype)

    print("\n[4/5] Running Standalone CE & Chunked Linear+CE 128K-Vocab VRAM Benchmarks...")
    vram_points = run_vram_benchmark(dtype)
    lce_points = run_linear_ce_benchmark(dtype)

    print("\n[5/5] Running End-to-End Llama-3-8B Decoder Layer Benchmark (B=2, S=1024)...")
    block_res = run_llama3_block_benchmark(dtype)

    print_markdown_tables(gpu, args.dtype, bench_results, l2_points, vram_points, lce_points, block_res)
    plot_results(args.save_plot, gpu, args.dtype, bench_results, l2_points, vram_points, lce_points, block_res)


if __name__ == "__main__":
    main()
