"""Computational efficiency and hardware benchmarking module."""

from typing import Dict, Any, Optional
import time
import os
import torch
import torch.nn as nn


def measure_model_efficiency(
    model: nn.Module,
    sample_input: Dict[str, torch.Tensor],
    warmup_runs: int = 10,
    benchmark_runs: int = 50,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> Dict[str, Any]:
    """Measures parameter counts, FLOPs estimate, peak VRAM, and inference latency/throughput."""
    device = torch.device(device)
    model = model.to(device).eval()

    # Move sample inputs to device
    inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in sample_input.items()}

    # Parameter counting
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Estimate theoretical FLOPs for 1 forward pass
    # Using linear layer parameter multiplier ~ 2 * FLOPs per weight
    estimated_flops = 2 * total_params * inputs.get("embeddings", torch.empty(1, 10)).shape[1]

    # Warmup
    with torch.no_grad():
        for _ in range(warmup_runs):
            _ = model(**inputs)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    # Benchmark latency
    latencies = []
    batch_size = inputs.get("embeddings", torch.empty(1)).shape[0]

    with torch.no_grad():
        t0 = time.perf_counter()
        for _ in range(benchmark_runs):
            t_start = time.perf_counter()
            _ = model(**inputs)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            latencies.append((time.perf_counter() - t_start) * 1000.0)  # ms
        total_time = time.perf_counter() - t0

    avg_latency_ms = float(sum(latencies) / len(latencies))
    throughput = float((benchmark_runs * batch_size) / total_time)

    peak_vram_mb = 0.0
    if device.type == "cuda":
        peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024 * 1024))

    return {
        "total_parameters": int(total_params),
        "trainable_parameters": int(trainable_params),
        "estimated_flops": int(estimated_flops),
        "latency_ms": round(avg_latency_ms, 2),
        "throughput_seq_per_sec": round(throughput, 1),
        "peak_vram_mb": round(peak_vram_mb, 2),
    }
