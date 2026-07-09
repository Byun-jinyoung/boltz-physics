"""Performance profiling utilities for Boltz potential calculations.

This module provides timing instrumentation and cache statistics tracking
specifically for force field potential computations.
"""

import json
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Optional

# Try to import torch for GPU memory tracking
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


# Global storage for timing statistics
_timing_stats: Dict[str, Dict[str, Any]] = defaultdict(
    lambda: {"total_time": 0.0, "call_count": 0, "min_time": float("inf"), "max_time": 0.0}
)

# Global storage for cache statistics
_cache_stats: Dict[str, Dict[str, int]] = defaultdict(lambda: {"hits": 0, "misses": 0})

# Global storage for GPU memory statistics (in MB)
_gpu_memory_stats: Dict[str, Dict[str, float]] = defaultdict(
    lambda: {"allocated": 0.0, "reserved": 0.0, "peak_allocated": 0.0, "call_count": 0}
)


@contextmanager
def Timer(label: str, enabled: bool = True):
    """Context manager for timing code blocks.

    Measures wall-clock time using time.perf_counter() and stores
    cumulative statistics in a global dictionary.

    Args:
        label: Descriptive label for the timed operation
        enabled: If False, timing is skipped (for conditional profiling)

    Usage:
        >>> with Timer("my_operation"):
        ...     expensive_computation()

    Example with conditional profiling:
        >>> with Timer("optional_timing", enabled=debug_mode):
        ...     some_code()
    """
    if not enabled:
        yield
        return

    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start

        # Update statistics
        stats = _timing_stats[label]
        stats["total_time"] += elapsed
        stats["call_count"] += 1
        stats["min_time"] = min(stats["min_time"], elapsed)
        stats["max_time"] = max(stats["max_time"], elapsed)
        stats["avg_time"] = stats["total_time"] / stats["call_count"]


def record_cache_hit(cache_name: str) -> None:
    """Record a cache hit for the specified cache.

    Args:
        cache_name: Name of the cache (e.g., 'h_charge_cache')
    """
    _cache_stats[cache_name]["hits"] += 1


def record_cache_miss(cache_name: str) -> None:
    """Record a cache miss for the specified cache.

    Args:
        cache_name: Name of the cache (e.g., 'h_charge_cache')
    """
    _cache_stats[cache_name]["misses"] += 1


def get_cache_stats(cache_name: str) -> Dict[str, Any]:
    """Get statistics for a specific cache.

    Args:
        cache_name: Name of the cache

    Returns:
        Dictionary with 'hits', 'misses', 'total', and 'hit_rate'
    """
    stats = _cache_stats[cache_name]
    total = stats["hits"] + stats["misses"]
    hit_rate = stats["hits"] / total if total > 0 else 0.0

    return {
        "hits": stats["hits"],
        "misses": stats["misses"],
        "total": total,
        "hit_rate": hit_rate,
    }


def get_profiling_stats() -> Dict[str, Any]:
    """Get all profiling statistics.

    Returns:
        Dictionary with 'timing', 'cache', and 'gpu_memory' statistics
    """
    # Convert timing stats to regular dict for JSON serialization
    timing = {}
    for label, stats in _timing_stats.items():
        timing[label] = dict(stats)

    # Convert cache stats and calculate hit rates
    cache = {}
    for cache_name in _cache_stats:
        cache[cache_name] = get_cache_stats(cache_name)

    # Get GPU memory stats
    gpu_memory = get_gpu_memory_stats()

    return {
        "timing": timing,
        "cache": cache,
        "gpu_memory": gpu_memory,
    }


def reset_profiling_stats() -> None:
    """Reset all profiling statistics.

    Useful for starting fresh measurements between different test runs.
    """
    _timing_stats.clear()
    _cache_stats.clear()
    _gpu_memory_stats.clear()

    # Reset PyTorch's peak memory tracking if available
    if TORCH_AVAILABLE and torch.cuda.is_available():
        try:
            torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass


def export_profiling_stats(output_path: Optional[Path] = None, filename: str = "profiling_stats.json") -> Path:
    """Export profiling statistics to a JSON file.

    Args:
        output_path: Directory to write the JSON file. If None, uses current directory.
        filename: Name of the output file (default: profiling_stats.json)

    Returns:
        Path to the created JSON file

    Example:
        >>> export_profiling_stats(Path("boltz_results/my_run"))
        PosixPath('boltz_results/my_run/profiling_stats.json')
    """
    if output_path is None:
        output_path = Path.cwd()
    else:
        output_path = Path(output_path)

    # Ensure directory exists
    output_path.mkdir(parents=True, exist_ok=True)

    # Get all stats
    stats = get_profiling_stats()

    # Write to file
    output_file = output_path / filename
    with open(output_file, "w") as f:
        json.dump(stats, f, indent=2)

    return output_file


def record_timing(label: str, elapsed_time: float) -> None:
    """Manually record a timing measurement.

    This is useful for timing large code blocks that can't easily use
    the Timer context manager.

    Args:
        label: Descriptive label for the operation
        elapsed_time: Elapsed time in seconds
    """
    stats = _timing_stats[label]
    stats["total_time"] += elapsed_time
    stats["call_count"] += 1
    stats["min_time"] = min(stats["min_time"], elapsed_time)
    stats["max_time"] = max(stats["max_time"], elapsed_time)
    stats["avg_time"] = stats["total_time"] / stats["call_count"]


def get_gpu_memory_usage() -> Dict[str, float]:
    """Get current GPU memory usage in MB.

    Returns:
        Dictionary with 'allocated', 'reserved', and 'peak_allocated' in MB.
        Returns empty dict if CUDA is not available.
    """
    if not TORCH_AVAILABLE or not torch.cuda.is_available():
        return {}

    try:
        # Convert bytes to MB
        return {
            "allocated": torch.cuda.memory_allocated() / 1024**2,
            "reserved": torch.cuda.memory_reserved() / 1024**2,
            "peak_allocated": torch.cuda.max_memory_allocated() / 1024**2,
        }
    except Exception:
        return {}


def record_gpu_memory(label: str) -> None:
    """Record current GPU memory usage for the given operation.

    Args:
        label: Descriptive label for the operation
    """
    if not TORCH_AVAILABLE or not torch.cuda.is_available():
        return

    try:
        mem_stats = get_gpu_memory_usage()
        if mem_stats:
            stats = _gpu_memory_stats[label]
            stats["allocated"] = max(stats["allocated"], mem_stats["allocated"])
            stats["reserved"] = max(stats["reserved"], mem_stats["reserved"])
            stats["peak_allocated"] = max(stats["peak_allocated"], mem_stats["peak_allocated"])
            stats["call_count"] += 1
    except Exception:
        pass  # Silently fail if GPU memory tracking fails


def get_gpu_memory_stats() -> Dict[str, Dict[str, float]]:
    """Get all GPU memory statistics.

    Returns:
        Dictionary mapping labels to their GPU memory stats.
    """
    return dict(_gpu_memory_stats)


def print_profiling_summary() -> None:
    """Print a human-readable summary of profiling statistics to console.

    This is useful for quick inspection during development.
    """
    stats = get_profiling_stats()

    print("\n" + "=" * 80)
    print("PERFORMANCE PROFILING SUMMARY")
    print("=" * 80)

    # Print timing statistics
    if stats["timing"]:
        print("\nTiming Statistics:")
        print("-" * 80)
        print(f"{'Operation':<40} {'Calls':>8} {'Total (s)':>12} {'Avg (s)':>12} {'Min (s)':>12} {'Max (s)':>12}")
        print("-" * 80)

        for label, data in sorted(stats["timing"].items()):
            print(
                f"{label:<40} {data['call_count']:>8} "
                f"{data['total_time']:>12.4f} {data['avg_time']:>12.4f} "
                f"{data['min_time']:>12.4f} {data['max_time']:>12.4f}"
            )

    # Print cache statistics
    if stats["cache"]:
        print("\nCache Statistics:")
        print("-" * 80)
        print(f"{'Cache Name':<40} {'Hits':>10} {'Misses':>10} {'Total':>10} {'Hit Rate':>12}")
        print("-" * 80)

        for cache_name, data in sorted(stats["cache"].items()):
            hit_rate_pct = data["hit_rate"] * 100
            print(
                f"{cache_name:<40} {data['hits']:>10} {data['misses']:>10} "
                f"{data['total']:>10} {hit_rate_pct:>11.1f}%"
            )

    # Print GPU memory statistics
    if stats["gpu_memory"]:
        print("\nGPU Memory Statistics (MB):")
        print("-" * 80)
        print(f"{'Operation':<40} {'Calls':>8} {'Allocated':>15} {'Reserved':>15} {'Peak Alloc':>15}")
        print("-" * 80)

        for label, data in sorted(stats["gpu_memory"].items()):
            print(
                f"{label:<40} {data['call_count']:>8} "
                f"{data['allocated']:>15.2f} {data['reserved']:>15.2f} "
                f"{data['peak_allocated']:>15.2f}"
            )

    print("=" * 80 + "\n")
