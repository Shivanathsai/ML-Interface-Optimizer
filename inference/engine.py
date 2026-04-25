"""
engine.py — Optimized Batched Inference Engine

Key optimizations:
  1. Dynamic batching — accumulates requests up to max_batch_size or timeout
  2. Request queue with asyncio — non-blocking concurrent inference
  3. Optional fused C++ kernel (fused_ops) replacing ReLU + LayerNorm
  4. Thread-safe result futures for caller synchronization
  5. Prometheus-style metrics: latency histogram, queue depth, throughput

Architecture:
  Caller → RequestQueue → BatchAssembler → Model.forward → ResultFuture
"""

import asyncio
import time
import threading
import queue
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
from collections import defaultdict
import torch
import torch.nn as nn


@dataclass
class InferenceRequest:
    """Single inference request with result future."""
    request_id: str
    input_ids: torch.Tensor           # shape: (seq_len,)
    future: asyncio.Future = field(default_factory=asyncio.Future)
    arrival_time: float = field(default_factory=time.perf_counter)


@dataclass
class BatchResult:
    """Result for a batched inference call."""
    request_ids: List[str]
    logits: torch.Tensor              # shape: (batch, num_classes)
    latency_ms: float


class LatencyHistogram:
    """
    Simple latency histogram with p50/p95/p99 percentiles.
    Thread-safe via GIL (appending to list).
    """

    def __init__(self, max_samples: int = 10000):
        self._samples: List[float] = []
        self._max = max_samples

    def record(self, ms: float):
        if len(self._samples) >= self._max:
            self._samples.pop(0)
        self._samples.append(ms)

    def percentile(self, p: float) -> float:
        if not self._samples:
            return 0.0
        sorted_s = sorted(self._samples)
        idx = int(p / 100 * len(sorted_s))
        return sorted_s[min(idx, len(sorted_s) - 1)]

    def stats(self) -> Dict[str, float]:
        return {
            "p50_ms":  self.percentile(50),
            "p95_ms":  self.percentile(95),
            "p99_ms":  self.percentile(99),
            "mean_ms": sum(self._samples) / max(len(self._samples), 1),
            "count":   len(self._samples),
        }


class InferenceEngine:
    """
    High-throughput inference engine with dynamic batching.

    Args:
        model:           Trained (optionally quantized) PyTorch model
        max_batch_size:  Maximum requests per forward pass
        max_wait_ms:     Max time to wait for a full batch (dynamic batching window)
        device:          Inference device
        use_fused_ops:   Replace ReLU+LayerNorm with custom C++ kernel
    """

    def __init__(
        self,
        model: nn.Module,
        max_batch_size: int = 32,
        max_wait_ms: float = 10.0,
        device: str = "cpu",
        use_fused_ops: bool = False,
    ):
        self.model = model.to(device).eval()
        self.max_batch_size = max_batch_size
        self.max_wait_ms = max_wait_ms / 1000.0  # convert to seconds
        self.device = device
        self.use_fused_ops = use_fused_ops

        # Request queue (thread-safe)
        self._queue: queue.Queue = queue.Queue()
        self._stop_event = threading.Event()

        # Metrics
        self.latency_hist = LatencyHistogram()
        self._total_requests = 0
        self._total_batches = 0
        self._start_time = time.perf_counter()

        # Install fused C++ kernel if requested
        if use_fused_ops:
            self._install_fused_ops()

        # Start background inference thread
        self._worker_thread = threading.Thread(
            target=self._inference_loop, daemon=True
        )
        self._worker_thread.start()

    def _install_fused_ops(self):
        """Replace ReLU + LayerNorm with custom fused C++ kernel."""
        try:
            import fused_ops
            # Monkey-patch the FeedForward forward method in each TransformerBlock
            for block in self.model.layers:
                norm2 = block.norm2
                ff = block.ff

                def make_fused_forward(layer_norm, feed_forward):
                    original_forward = feed_forward.forward

                    def fused_forward(x: torch.Tensor) -> torch.Tensor:
                        # Replace separate ReLU(fc1(x)) + LayerNorm with fused kernel
                        pre = feed_forward.fc1(x)
                        fused = fused_ops.fused_relu_layernorm(
                            pre, layer_norm.weight, layer_norm.bias, eps=1e-5
                        )
                        return feed_forward.fc2(feed_forward.dropout(fused))

                    return fused_forward

                block.ff.forward = make_fused_forward(norm2, ff)
            print("  ✓ Fused C++ ReLU+LayerNorm kernel installed")
        except ImportError:
            print("  ⚠ fused_ops not found — build with: python cpp_extension/setup.py install")
            self.use_fused_ops = False

    def submit(self, request: InferenceRequest):
        """Submit a request to the inference queue."""
        self._queue.put(request)

    def _collect_batch(self) -> List[InferenceRequest]:
        """
        Collect up to max_batch_size requests within max_wait_ms window.
        Implements dynamic batching — waits for a full batch or timeout.
        """
        batch: List[InferenceRequest] = []
        deadline = time.perf_counter() + self.max_wait_ms

        while len(batch) < self.max_batch_size:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                break
            try:
                req = self._queue.get(timeout=remaining)
                batch.append(req)
            except queue.Empty:
                break

        return batch

    @torch.no_grad()
    def _run_batch(self, batch: List[InferenceRequest]) -> BatchResult:
        """Run a single batched forward pass."""
        t0 = time.perf_counter()

        # Stack inputs → (B, seq_len)
        input_ids = torch.stack([req.input_ids for req in batch]).to(self.device)

        logits = self.model(input_ids)

        latency_ms = (time.perf_counter() - t0) * 1000
        return BatchResult(
            request_ids=[req.request_id for req in batch],
            logits=logits.cpu(),
            latency_ms=latency_ms,
        )

    def _inference_loop(self):
        """Background worker: batch → infer → resolve futures."""
        loop = asyncio.new_event_loop()

        while not self._stop_event.is_set():
            batch = self._collect_batch()
            if not batch:
                continue

            result = self._run_batch(batch)

            # Record metrics
            self.latency_hist.record(result.latency_ms)
            self._total_requests += len(batch)
            self._total_batches += 1

            # Resolve each request's future
            for i, req in enumerate(batch):
                if not req.future.done():
                    loop.call_soon_threadsafe(
                        req.future.get_loop().call_soon_threadsafe,
                        req.future.set_result,
                        result.logits[i],
                    )

    def get_metrics(self) -> Dict[str, Any]:
        """Return current engine performance metrics."""
        elapsed = time.perf_counter() - self._start_time
        return {
            "throughput_rps": self._total_requests / max(elapsed, 1e-9),
            "avg_batch_size": self._total_requests / max(self._total_batches, 1),
            "queue_depth": self._queue.qsize(),
            "latency": self.latency_hist.stats(),
        }

    def shutdown(self):
        self._stop_event.set()
        self._worker_thread.join(timeout=5)


# ── Standalone benchmark ──────────────────────────────────────────────────────

def benchmark_engine(model: nn.Module, n_requests: int = 1000, max_batch: int = 32):
    """Benchmark the inference engine end-to-end."""
    engine = InferenceEngine(model, max_batch_size=max_batch, max_wait_ms=5.0)

    dummy_ids = torch.randint(1, 30522, (128,))
    start = time.perf_counter()

    for i in range(n_requests):
        req = InferenceRequest(
            request_id=f"req_{i}",
            input_ids=dummy_ids.clone(),
        )
        engine.submit(req)

    # Wait for queue to drain
    while engine._queue.qsize() > 0:
        time.sleep(0.01)

    elapsed = time.perf_counter() - start
    metrics = engine.get_metrics()

    print(f"\nEngine Benchmark ({n_requests} requests, max_batch={max_batch})")
    print(f"  Throughput:    {n_requests / elapsed:.0f} req/s")
    print(f"  Avg Batch:     {metrics['avg_batch_size']:.1f}")
    print(f"  Latency p50:   {metrics['latency']['p50_ms']:.2f}ms")
    print(f"  Latency p99:   {metrics['latency']['p99_ms']:.2f}ms")

    engine.shutdown()
    return metrics
