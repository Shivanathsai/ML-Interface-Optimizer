"""
compiler_optimize.py — PyTorch 2.0 Compiler Optimization (torch.compile)

Covers Annapurna JD tracks:
  - Framework Optimization (PyTorch, JAX)
  - Compiler Development & Optimization
  - Performance Analysis Tools
  - Fleet Management & Automation

PyTorch 2.0 introduces torch.compile() which lowers Python/PyTorch IR into
optimized kernels via TorchDynamo (graph capture) + TorchInductor (backend codegen).

Pipeline:
  1. Capture computation graph via TorchDynamo (bytecode analysis)
  2. Lower to Inductor IR → generate optimized C++/CUDA via Triton
  3. Benchmark compiled vs eager vs TorchScript across backends
  4. Profile graph breaks (points where compiler falls back to eager)
  5. Export compiled model for fleet deployment via torch.export

Usage:
  python compiler_optimize.py --backend inductor
  python compiler_optimize.py --backend eager          # baseline
  python compiler_optimize.py --compare-all-backends
"""

import argparse
import time
import json
import os
import statistics
from typing import Dict, List, Any
import torch
import torch.nn as nn
import sys
sys.path.insert(0, ".")

from training.model import TransformerClassifier


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default=None)
    parser.add_argument("--backend", type=str, default="inductor",
                        choices=["inductor", "eager", "aot_eager", "cudagraphs"],
                        help="torch.compile backend")
    parser.add_argument("--compare-all-backends", action="store_true",
                        help="Benchmark all available backends")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--seq_len", type=int, default=128)
    parser.add_argument("--n_iters", type=int, default=200)
    parser.add_argument("--export_path", type=str, default="checkpoints/compiled_model.pt2",
                        help="Path to export compiled model for fleet deployment")
    parser.add_argument("--output", type=str, default="benchmarks/compiler_results.json")
    return parser.parse_args()


# ── Compilation Backends ──────────────────────────────────────────────────────

BACKENDS = {
    "eager": {
        "description": "Baseline PyTorch eager mode (no compilation)",
        "compile_kwargs": None,  # No compilation
    },
    "inductor": {
        "description": "TorchInductor — generates optimized Triton/C++ kernels",
        "compile_kwargs": {"backend": "inductor", "mode": "max-autotune"},
    },
    "aot_eager": {
        "description": "Ahead-of-time trace with eager dispatch (debug/correctness)",
        "compile_kwargs": {"backend": "aot_eager"},
    },
    "cudagraphs": {
        "description": "CUDA Graphs — eliminates CPU overhead for repeated kernel launches",
        "compile_kwargs": {"backend": "cudagraphs"},
    },
}


# ── Core benchmark ────────────────────────────────────────────────────────────

def measure_latency(
    model: nn.Module,
    input_ids: torch.Tensor,
    n_iters: int,
    device: str,
) -> Dict[str, float]:
    """Latency measurement with CUDA sync for accurate GPU timing."""
    use_cuda = device == "cuda" and torch.cuda.is_available()
    latencies: List[float] = []

    with torch.no_grad():
        for _ in range(max(20, n_iters // 10)):  # warmup — crucial for compiled models
            model(input_ids)
        if use_cuda:
            torch.cuda.synchronize()

        for _ in range(n_iters):
            if use_cuda:
                s = torch.cuda.Event(enable_timing=True)
                e = torch.cuda.Event(enable_timing=True)
                s.record(); model(input_ids); e.record()
                torch.cuda.synchronize()
                latencies.append(s.elapsed_time(e))
            else:
                t0 = time.perf_counter()
                model(input_ids)
                latencies.append((time.perf_counter() - t0) * 1000)

    latencies.sort()
    n = len(latencies)
    return {
        "p50_ms":  latencies[int(0.50 * n)],
        "p95_ms":  latencies[int(0.95 * n)],
        "p99_ms":  latencies[int(0.99 * n)],
        "mean_ms": statistics.mean(latencies),
    }


def compile_model(model: nn.Module, backend: str, device: str) -> nn.Module:
    """
    Apply torch.compile() with the specified backend.
    TorchDynamo traces the forward pass bytecode → builds FX graph →
    TorchInductor lowers to Triton/C++ → JIT-compiles optimized kernels.
    """
    cfg = BACKENDS[backend]
    if cfg["compile_kwargs"] is None:
        return model  # eager — no compilation

    compiled = torch.compile(model, **cfg["compile_kwargs"])
    print(f"  Compiled with backend='{backend}' ({cfg['description']})")
    return compiled


# ── Graph break analysis ──────────────────────────────────────────────────────

def analyze_graph_breaks(model: nn.Module, input_ids: torch.Tensor) -> Dict[str, Any]:
    """
    Identify graph breaks — points where TorchDynamo cannot trace
    and falls back to eager execution. Fewer breaks = better compilation.
    """
    graph_breaks = []
    original_break_fn = torch._dynamo.graph_break

    def tracking_break(*args, **kwargs):
        graph_breaks.append({
            "reason": str(args[0]) if args else "unknown",
        })
        return original_break_fn(*args, **kwargs)

    torch._dynamo.reset()

    # Compile with explain=True to surface break reasons
    explanation = torch._dynamo.explain(model)(input_ids)

    return {
        "num_graphs": len(explanation.graphs),
        "num_graph_breaks": explanation.graph_break_count,
        "break_reasons": [str(r) for r in explanation.break_reasons],
        "ops_per_graph": [g.graph.graph._graph_namespace for g in explanation.graphs]
                          if explanation.graphs else [],
    }


# ── TorchScript export (alternative IR) ──────────────────────────────────────

def export_torchscript(model: nn.Module, input_ids: torch.Tensor, path: str):
    """
    Export via TorchScript tracing — produces a serializable IR
    that can be loaded in C++/Java without Python runtime.
    Complementary to torch.compile for production fleet deployment.
    """
    model.eval()
    with torch.no_grad():
        traced = torch.jit.trace(model, input_ids)

    # Optimize TorchScript graph
    optimized = torch.jit.optimize_for_inference(traced)

    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    optimized.save(path)
    size_mb = os.path.getsize(path) / (1024 ** 2)
    print(f"  TorchScript model saved → {path} ({size_mb:.1f} MB)")
    return optimized


# ── torch.export (PT2 export format for fleet) ────────────────────────────────

def export_pt2(model: nn.Module, input_ids: torch.Tensor, path: str):
    """
    torch.export — PyTorch 2.0 export format.
    Produces a full graph (no graph breaks) suitable for:
      - Deployment to inference fleet without Python
      - AOT compilation to device-specific binaries
      - Integration with ExecuTorch for edge/mobile
    """
    model.eval()
    try:
        exported = torch.export.export(
            model,
            args=(input_ids,),
            strict=True,
        )
        # Save exported program
        torch.export.save(exported, path)
        print(f"  PT2 export saved → {path}")
        print(f"  Graph nodes: {len(list(exported.graph.nodes))}")
        return exported
    except Exception as e:
        print(f"  PT2 export failed (expected for dynamic control flow): {e}")
        return None


# ── Fleet deployment simulation ───────────────────────────────────────────────

def simulate_fleet_benchmark(
    compiled_model: nn.Module,
    n_replicas: int,
    seq_len: int,
    device: str,
    n_iters: int = 100,
) -> Dict[str, float]:
    """
    Simulate fleet-level throughput with N model replicas.
    Represents a real inference fleet where multiple model instances
    serve concurrent requests across different worker processes.

    In production (Annapurna/AWS context):
      - Each replica runs on a separate Inferentia2 / Trainium chip
      - torch.compile generates chip-specific Neuron kernels
      - Fleet manager routes requests + monitors per-replica health
    """
    import concurrent.futures
    import threading

    results_lock = threading.Lock()
    total_requests = [0]
    start = time.perf_counter()

    def replica_worker(replica_id: int):
        ids = torch.randint(1, 30522, (1, seq_len)).to(device)
        count = 0
        with torch.no_grad():
            for _ in range(n_iters):
                compiled_model(ids)
                count += 1
        with results_lock:
            total_requests[0] += count

    with concurrent.futures.ThreadPoolExecutor(max_workers=n_replicas) as executor:
        futures = [executor.submit(replica_worker, i) for i in range(n_replicas)]
        concurrent.futures.wait(futures)

    elapsed = time.perf_counter() - start
    return {
        "replicas": n_replicas,
        "total_requests": total_requests[0],
        "fleet_throughput_rps": total_requests[0] / elapsed,
        "per_replica_rps": total_requests[0] / elapsed / n_replicas,
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args = get_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    all_results = {}

    print(f"\nPyTorch 2.0 Compiler Optimization")
    print(f"Device: {device} | Batch: {args.batch_size} | Seq: {args.seq_len}")
    print(f"torch version: {torch.__version__}\n")

    # Load model
    fp32_model = TransformerClassifier()
    if args.model_path:
        ckpt = torch.load(args.model_path, map_location="cpu")
        fp32_model.load_state_dict(ckpt["model_state_dict"])
    fp32_model = fp32_model.to(device).eval()

    input_ids = torch.randint(1, 30522, (args.batch_size, args.seq_len)).to(device)

    # ── Backends to benchmark ─────────────────────────────────────────────
    backends = list(BACKENDS.keys()) if args.compare_all_backends else ["eager", args.backend]
    # Remove CUDA-only backends on CPU
    if device == "cpu":
        backends = [b for b in backends if b != "cudagraphs"]

    # ── Per-backend benchmark ─────────────────────────────────────────────
    eager_p50 = None
    print(f"{'Backend':<20} {'p50(ms)':>8} {'p99(ms)':>8} {'Speedup':>8}  Description")
    print("─" * 80)

    for backend in backends:
        torch._dynamo.reset()
        model = compile_model(fp32_model, backend, device)
        lat = measure_latency(model, input_ids, args.n_iters, device)

        if backend == "eager":
            eager_p50 = lat["p50_ms"]
        speedup = eager_p50 / lat["p50_ms"] if eager_p50 else 1.0

        desc = BACKENDS[backend]["description"][:45]
        print(f"  {backend:<18} {lat['p50_ms']:>8.2f} {lat['p99_ms']:>8.2f} {speedup:>7.2f}x  {desc}")
        all_results[backend] = {**lat, "speedup": speedup}

    # ── Graph break analysis ──────────────────────────────────────────────
    print("\n── Graph Break Analysis (TorchDynamo) ──────────────────────────────────")
    try:
        torch._dynamo.reset()
        breaks = analyze_graph_breaks(fp32_model, input_ids)
        print(f"  Graphs captured:  {breaks['num_graphs']}")
        print(f"  Graph breaks:     {breaks['num_graph_breaks']}")
        if breaks["break_reasons"]:
            print("  Break reasons:")
            for r in breaks["break_reasons"][:3]:
                print(f"    • {r[:80]}")
        else:
            print("  ✓ No graph breaks — full graph compilation achieved")
    except Exception as e:
        print(f"  Graph break analysis: {e}")

    # ── TorchScript export ────────────────────────────────────────────────
    print("\n── Model Export ────────────────────────────────────────────────────────")
    ts_path = "checkpoints/model_torchscript.pt"
    ts_model = export_torchscript(fp32_model, input_ids[:1], ts_path)

    # Verify TorchScript output matches eager
    with torch.no_grad():
        eager_out = fp32_model(input_ids[:1])
        ts_out = ts_model(input_ids[:1])
        max_diff = (eager_out - ts_out).abs().max().item()
        print(f"  TorchScript vs eager max diff: {max_diff:.2e} {'✓' if max_diff < 1e-4 else '⚠'}")

    # ── PT2 export ───────────────────────────────────────────────────────
    pt2_path = args.export_path
    export_pt2(fp32_model, input_ids[:1], pt2_path)

    # ── Fleet simulation ──────────────────────────────────────────────────
    print("\n── Fleet Deployment Simulation ─────────────────────────────────────────")
    best_backend = max(all_results, key=lambda b: all_results[b].get("speedup", 1.0))
    torch._dynamo.reset()
    best_model = compile_model(fp32_model, best_backend, device)

    for n_replicas in [1, 2, 4]:
        fleet = simulate_fleet_benchmark(best_model, n_replicas, args.seq_len, device)
        print(
            f"  {n_replicas} replica(s): "
            f"{fleet['fleet_throughput_rps']:>8.0f} total req/s  |  "
            f"{fleet['per_replica_rps']:>6.0f} req/s per replica"
        )

    # ── Save results ──────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(args.output) if os.path.dirname(args.output) else ".", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n  ✓ Compiler benchmark results → {args.output}")

    # ── Summary ───────────────────────────────────────────────────────────
    if "inductor" in all_results:
        ind = all_results["inductor"]
        print(f"\n  ✓ Best backend: inductor  |  speedup={ind['speedup']:.2f}x  |  p50={ind['p50_ms']:.2f}ms")


if __name__ == "__main__":
    main()
