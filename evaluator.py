#!/usr/bin/env python3
"""
Click Removal Evaluator

Automated evaluation of click removal algorithms using clean/degraded audio pairs.
Computes objective metrics to compare algorithm quality without human listening tests.

Usage:
    # Evaluate a single algorithm
    python evaluator.py experiment/sample_no_click.wav \\
        "experiment/sample_with_click (145bpm @3\4).wav" \\
        --bpm 145 --time-sig 3 --algo lpc

    # Compare all algorithms
    python evaluator.py experiment/sample_no_click.wav \\
        "experiment/sample_with_click (145bpm @3\4).wav" \\
        --bpm 145 --time-sig 3 --compare-all
"""

import argparse
from dataclasses import dataclass
from typing import Dict, List, Optional, Type

import numpy as np

from click_remover import ClickRemover, get_beat_positions, load_audio
from eval_metrics import (
    compute_composite_score,
    evaluate_reconstruction,
    interpret_metrics,
    print_metrics,
)
from janssen_click_remover import JanssenClickRemover
from lpc_click_remover import LPCClickRemover
from spectral_click_remover import SpectralClickRemover

ALGORITHMS: Dict[str, Type[ClickRemover]] = {
    "lpc": LPCClickRemover,
    "janssen": JanssenClickRemover,
    "spectral": SpectralClickRemover,
}


@dataclass
class EvaluationResult:
    """Result of evaluating a single algorithm configuration."""

    algorithm: str
    params: Dict
    metrics: Dict[str, float]
    composite_score: float
    quality: Dict[str, str]


def evaluate_algorithm(
    clean_audio: np.ndarray,
    degraded_audio: np.ndarray,
    sample_rate: int,
    algorithm: str,
    bpm: float,
    duration: float,
    beep_duration_ms: float,
    params: Optional[Dict] = None,
    verbose: bool = False,
) -> EvaluationResult:
    """
    Evaluate a click removal algorithm.

    Process:
    1. Apply algorithm to degraded audio
    2. Compare result to clean audio using objective metrics
    3. Return metrics and composite score

    Args:
        clean_audio: Ground truth clean audio
        degraded_audio: Audio with clicks to remove
        sample_rate: Sample rate in Hz
        algorithm: Algorithm name ('lpc', 'janssen', 'spectral')
        bpm: Beats per minute
        duration: Duration to process in seconds
        beep_duration_ms: Beep duration in milliseconds
        params: Optional algorithm parameters
        verbose: Print progress

    Returns:
        EvaluationResult with metrics and scores
    """
    if algorithm not in ALGORITHMS:
        raise ValueError(
            f"Unknown algorithm: {algorithm}. Available: {list(ALGORITHMS.keys())}"
        )

    # Create remover with params
    cls = ALGORITHMS[algorithm]
    if params:
        # Filter to valid params for this algorithm
        valid_params = {k: v for k, v in params.items() if k != "beep_duration_ms"}
        remover = cls(**valid_params)
    else:
        remover = cls()

    # Get beat positions
    beat_positions = get_beat_positions(sample_rate, bpm, duration)

    if verbose:
        print(f"  Algorithm: {algorithm}")
        print(f"  Params: {remover.get_params()}")
        print(f"  Beats to process: {len(beat_positions)}")

    # Process audio
    reconstructed = remover.process(
        degraded_audio.copy(), sample_rate, beat_positions, beep_duration_ms
    )

    # Handle stereo by evaluating channel-wise and averaging
    if clean_audio.ndim == 2:
        metrics_list = []
        for ch in range(clean_audio.shape[1]):
            ch_metrics = evaluate_reconstruction(
                clean_audio[:, ch], reconstructed[:, ch], sample_rate
            )
            metrics_list.append(ch_metrics)

        # Average metrics across channels
        metrics = {}
        for key in metrics_list[0].keys():
            metrics[key] = np.mean([m[key] for m in metrics_list])
    else:
        metrics = evaluate_reconstruction(clean_audio, reconstructed, sample_rate)

    composite = compute_composite_score(metrics)
    quality = interpret_metrics(metrics)

    return EvaluationResult(
        algorithm=algorithm,
        params=remover.get_params().to_dict(),
        metrics=metrics,
        composite_score=composite,
        quality=quality,
    )


def compare_algorithms(
    clean_audio: np.ndarray,
    degraded_audio: np.ndarray,
    sample_rate: int,
    bpm: float,
    duration: float,
    beep_duration_ms: float,
    algorithms: Optional[List[str]] = None,
    algo_params: Optional[Dict[str, Dict]] = None,
    verbose: bool = True,
) -> List[EvaluationResult]:
    """
    Compare multiple algorithms on the same audio.

    Args:
        clean_audio: Ground truth clean audio
        degraded_audio: Audio with clicks
        sample_rate: Sample rate in Hz
        bpm: Beats per minute
        duration: Duration to process
        beep_duration_ms: Beep duration in ms
        algorithms: List of algorithms to compare (default: all)
        algo_params: Dict of algorithm-specific params
        verbose: Print progress

    Returns:
        List of EvaluationResult, sorted by composite score (best first)
    """
    if algorithms is None:
        algorithms = list(ALGORITHMS.keys())

    if algo_params is None:
        algo_params = {}

    results = []

    for algo in algorithms:
        if verbose:
            print(f"\nEvaluating {algo}...")

        params = algo_params.get(algo, {})
        result = evaluate_algorithm(
            clean_audio,
            degraded_audio,
            sample_rate,
            algo,
            bpm,
            duration,
            beep_duration_ms,
            params,
            verbose,
        )
        results.append(result)

    # Sort by composite score (higher is better)
    results.sort(key=lambda r: r.composite_score, reverse=True)

    return results


def print_comparison_table(results: List[EvaluationResult]):
    """Print a comparison table of algorithm results."""
    print("\n" + "=" * 80)
    print("  ALGORITHM COMPARISON (sorted by composite score)")
    print("=" * 80)

    # Header
    print(
        f"\n{'Rank':<5} {'Algorithm':<12} {'SNR':<10} {'SI-SDR':<10} {'LSD':<10} "
        f"{'Spec.Conv':<10} {'Score':<10}"
    )
    print("-" * 80)

    # Results
    for i, result in enumerate(results, 1):
        m = result.metrics
        print(
            f"{i:<5} {result.algorithm:<12} "
            f"{m['snr_db']:>7.2f} dB "
            f"{m['si_sdr_db']:>7.2f} dB "
            f"{m['lsd_db']:>7.2f} dB "
            f"{m['spectral_convergence']:>9.4f} "
            f"{result.composite_score:>9.4f}"
        )

    print("-" * 80)
    print(
        f"\n🏆 Best algorithm: {results[0].algorithm.upper()} (score: {results[0].composite_score:.4f})"
    )
    print()


def evaluate_baseline(
    clean_audio: np.ndarray,
    degraded_audio: np.ndarray,
    sample_rate: int,
) -> Dict[str, float]:
    """
    Compute baseline metrics (degraded vs clean without any processing).

    This shows how much the click damages the audio.
    """
    if clean_audio.ndim == 2:
        metrics_list = []
        for ch in range(clean_audio.shape[1]):
            ch_metrics = evaluate_reconstruction(
                clean_audio[:, ch], degraded_audio[:, ch], sample_rate
            )
            metrics_list.append(ch_metrics)
        metrics = {}
        for key in metrics_list[0].keys():
            metrics[key] = np.mean([m[key] for m in metrics_list])
    else:
        metrics = evaluate_reconstruction(clean_audio, degraded_audio, sample_rate)

    return metrics


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate click removal algorithms using objective metrics",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Evaluate LPC algorithm
    python evaluator.py clean.wav degraded.wav --bpm 145 --algo lpc

    # Compare all algorithms
    python evaluator.py clean.wav degraded.wav --bpm 145 --compare-all

    # Evaluate with specific duration
    python evaluator.py clean.wav degraded.wav --bpm 145 --duration 60 --algo janssen
        """,
    )

    parser.add_argument("clean", help="Clean audio file (ground truth)")
    parser.add_argument("degraded", help="Audio file with clicks to remove")
    parser.add_argument("--bpm", type=float, required=True, help="Beats per minute")
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Duration to process in seconds (default: entire file)",
    )
    parser.add_argument(
        "--beep-duration",
        type=float,
        default=80,
        help="Beep duration in ms (default: 80)",
    )
    parser.add_argument(
        "--time-sig",
        type=int,
        default=4,
        help="Time signature (default: 4)",
    )
    parser.add_argument(
        "--algo",
        choices=list(ALGORITHMS.keys()),
        default="lpc",
        help="Algorithm to evaluate (default: lpc)",
    )
    parser.add_argument(
        "--compare-all",
        action="store_true",
        help="Compare all algorithms",
    )
    parser.add_argument(
        "--show-baseline",
        action="store_true",
        help="Show baseline metrics (degraded vs clean)",
    )

    # Algorithm-specific params
    parser.add_argument("--lpc-order", type=int, default=512)
    parser.add_argument("--ar-order", type=int, default=128)
    parser.add_argument("--downbeat-freq", type=float, default=1547.0)
    parser.add_argument("--upbeat-freq", type=float, default=1135.0)

    args = parser.parse_args()

    # Load audio files
    print(f"Loading clean audio: {args.clean}")
    sample_rate, clean_audio, _ = load_audio(args.clean)

    print(f"Loading degraded audio: {args.degraded}")
    _, degraded_audio, _ = load_audio(args.degraded)

    # Determine duration
    if args.duration is None:
        duration = len(clean_audio) / sample_rate
    else:
        duration = args.duration

    # Truncate to duration
    max_samples = int(duration * sample_rate)
    if clean_audio.ndim == 1:
        clean_audio = clean_audio[:max_samples]
        degraded_audio = degraded_audio[:max_samples]
    else:
        clean_audio = clean_audio[:max_samples, :]
        degraded_audio = degraded_audio[:max_samples, :]

    print(f"\nSample rate: {sample_rate} Hz")
    print(f"Duration: {duration:.2f} seconds")
    print(f"BPM: {args.bpm}")
    print(f"Beep duration: {args.beep_duration} ms")

    # Show baseline if requested
    if args.show_baseline:
        print("\n" + "=" * 60)
        print("  BASELINE (degraded vs clean, no processing)")
        print("=" * 60)
        baseline = evaluate_baseline(clean_audio, degraded_audio, sample_rate)
        print_metrics(baseline, "Baseline Metrics (shows click damage)")

    # Build algo params
    algo_params = {
        "lpc": {"lpc_order": args.lpc_order},
        "janssen": {"ar_order": args.ar_order},
        "spectral": {
            "downbeat_freq": args.downbeat_freq,
            "upbeat_freq": args.upbeat_freq,
            "time_signature": args.time_sig,
        },
    }

    if args.compare_all:
        # Compare all algorithms
        results = compare_algorithms(
            clean_audio,
            degraded_audio,
            sample_rate,
            args.bpm,
            duration,
            args.beep_duration,
            algo_params=algo_params,
            verbose=True,
        )
        print_comparison_table(results)

        # Print detailed metrics for the winner
        winner = results[0]
        print_metrics(winner.metrics, f"Winner Details: {winner.algorithm.upper()}")

    else:
        # Evaluate single algorithm
        result = evaluate_algorithm(
            clean_audio,
            degraded_audio,
            sample_rate,
            args.algo,
            args.bpm,
            duration,
            args.beep_duration,
            algo_params.get(args.algo),
            verbose=True,
        )

        print_metrics(result.metrics, f"Results: {args.algo.upper()}")
        print(f"Composite Score: {result.composite_score:.4f}")


if __name__ == "__main__":
    main()
