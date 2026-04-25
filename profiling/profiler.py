"""
profiler.py — PyTorch Profiler + Bottleneck Analysis

Profiles model inference at operator level to identify:
  - CPU/CUDA time per operator
  - Memory allocation hotspots
  - Kernel launch overhead
  - Top bottlenecks (by self CPU time)

Output:
  - Console table: top 20 operators by self CPU time
  - Chrome trace JSON: open at chrome://tracing for visual timeline
  - Key time contributions: Attention vs FFN vs Embedding

Usage:
  python profiling/profiler.py --model_path checkpoints/model_best.pt
"""

import argparse
import json
import torch
import torch.nn as nn
from torch.profiler import profile, record_function, ProfilerActivity, schedule
import sys
sys.path.insert(0, ".")

from training.model import TransformerClassifier


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default=None,
                        help="Path to model checkpoint (None = random weights)")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--seq_len", type=int, default=128)
    parser.add_argument("--warmup_steps", type=int, default=5)
    parser.add_argument("--active_steps", type=int, default=10)
    parser.add_argument("--trace_output", type=str, default="profiling/trace.json",
                        help="Chrome trace output path")
    parser.add_argument("--device", type=str, default="cpu")
    return parser.parse_args()


def load_model(model_path, device) -> TransformerClassifier:
    model = TransformerClassifier()
    if model_path:
        ckpt = torch.load(model_path, map_location="cpu")
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"Loaded checkpoint: {model_path}")
    else:
        print("Using randomly initialized model (no checkpoint provided)")
    return model.to(device).eval()


def profile_model(model: nn.Module, args):
    """
    Run PyTorch Profiler with schedule:
      - warmup: skip first N steps (JIT warmup, cache warmup)
      - active: profile next N steps
    """
    device = args.device
    dummy_input = torch.randint(1, 30522, (args.batch_size, args.seq_len)).to(device)

    activities = [ProfilerActivity.CPU]
    if device == "cuda" and torch.cuda.is_available():
        activities.append(ProfilerActivity.CUDA)

    prof_schedule = schedule(
        wait=0,
        warmup=args.warmup_steps,
        active=args.active_steps,
        repeat=1,
    )

    print(f"\nProfiling {args.active_steps} steps (after {args.warmup_steps} warmup)...")

    with profile(
        activities=activities,
        schedule=prof_schedule,
        record_shapes=True,
        profile_memory=True,
        with_stack=True,
        on_trace_ready=torch.profiler.tensorboard_trace_handler("profiling/tb_logs"),
    ) as prof:
        for step in range(args.warmup_steps + args.active_steps):
            with torch.no_grad():
                with record_function("model_inference"):
                    with record_function("embedding"):
                        # Manual labeling for cleaner profiler output
                        pass
                    _ = model(dummy_input)
            prof.step()

    return prof


def analyze_profile(prof, trace_output: str):
    """Print operator table and save Chrome trace."""

    # ── Top operators by self CPU time ─────────────────────────────────────
    print("\n" + "="*80)
    print("TOP 20 OPERATORS BY SELF CPU TIME")
    print("="*80)
    print(prof.key_averages().table(
        sort_by="self_cpu_time_total",
        row_limit=20,
    ))

    # ── Memory summary ─────────────────────────────────────────────────────
    print("\n" + "="*80)
    print("TOP 10 OPERATORS BY SELF MEMORY USAGE")
    print("="*80)
    print(prof.key_averages().table(
        sort_by="self_cpu_memory_usage",
        row_limit=10,
    ))

    # ── Time breakdown by component ────────────────────────────────────────
    print("\n" + "="*80)
    print("COMPONENT TIME BREAKDOWN")
    print("="*80)

    component_times = {}
    for evt in prof.key_averages():
        name = evt.key
        cpu_ms = evt.self_cpu_time_total / 1000  # µs → ms

        if "attention" in name.lower() or "softmax" in name.lower():
            component_times.setdefault("Attention", 0)
            component_times["Attention"] += cpu_ms
        elif "linear" in name.lower() or "mm" in name.lower() or "addmm" in name.lower():
            component_times.setdefault("Linear/MatMul", 0)
            component_times["Linear/MatMul"] += cpu_ms
        elif "layer_norm" in name.lower() or "native_layer_norm" in name.lower():
            component_times.setdefault("LayerNorm", 0)
            component_times["LayerNorm"] += cpu_ms
        elif "embedding" in name.lower():
            component_times.setdefault("Embedding", 0)
            component_times["Embedding"] += cpu_ms
        elif "relu" in name.lower():
            component_times.setdefault("ReLU", 0)
            component_times["ReLU"] += cpu_ms

    total = sum(component_times.values()) or 1
    for comp, t in sorted(component_times.items(), key=lambda x: -x[1]):
        bar = "█" * int(t / total * 40)
        print(f"  {comp:<20} {t:8.2f}ms  {t/total*100:5.1f}%  {bar}")

    print("\n  → LayerNorm + ReLU together = fusion target for C++ kernel")

    # ── Chrome trace ───────────────────────────────────────────────────────
    import os
    os.makedirs(os.path.dirname(trace_output), exist_ok=True)
    prof.export_chrome_trace(trace_output)
    print(f"\n  ✓ Chrome trace saved → {trace_output}")
    print("    Open at: chrome://tracing → Load → select trace.json")


def main():
    args = get_args()
    model = load_model(args.model_path, args.device)

    print(f"Model parameters: {model.get_num_params():,}")
    print(f"Batch size: {args.batch_size} | Seq len: {args.seq_len} | Device: {args.device}")

    prof = profile_model(model, args)
    analyze_profile(prof, args.trace_output)


if __name__ == "__main__":
    main()
