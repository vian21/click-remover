#!/usr/bin/env python3
"""
Parameter Optimizer for Click Removal Algorithms

Automatically finds optimal parameters using blind quality metrics.
No clean reference audio required - uses click reduction effectiveness,
boundary smoothness, and energy consistency as optimization targets.

Default optimizer: scipy differential evolution (global optimization)

Usage:
    # Auto-tune LPC algorithm (default behavior)
    python param_optimizer.py input.wav --bpm 145 --algo lpc

    # Auto-tune all algorithms and compare
    python param_optimizer.py input.wav --bpm 145 --compare-all

    # Spectral requires beep frequencies
    python param_optimizer.py input.wav --bpm 145 --algo spectral \
        --downbeat-freq 1540 --upbeat-freq 1140
"""

import argparse
import json
import os
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy.optimize import differential_evolution

from click_remover import load_audio, detect_click_offset
from eval_metrics import (
    evaluate_blind,
    compute_blind_score,
    print_blind_metrics,
)

ALGORITHMS: Dict[str, type] = {}


def _load_algorithms():
    global ALGORITHMS
    if not ALGORITHMS:
        from lpc_click_remover import LPCClickRemover
        from janssen_click_remover import JanssenClickRemover
        from spectral_click_remover import SpectralClickRemover

        ALGORITHMS = {
            "lpc": LPCClickRemover,
            "janssen": JanssenClickRemover,
            "spectral": SpectralClickRemover,
        }


_load_algorithms()


@dataclass
class OptimizationResult:
    algorithm: str
    best_params: Dict[str, Any]
    best_score: float
    best_metrics: Dict[str, float]
    n_evaluations: int
    elapsed_seconds: float


INT_PARAMS = {
    "lpc_order",
    "pre_window",
    "post_extension",
    "ar_order",
    "outer_iterations",
    "n_fft",
    "hop_length",
    "fade_bins",
}


class ObjectiveFunction:
    """
    Picklable objective function for differential evolution.

    This class encapsulates all state needed to evaluate parameters,
    allowing multiprocessing to serialize and distribute the workload.
    """

    def __init__(
        self,
        audio: np.ndarray,
        sample_rate: int,
        algorithm: str,
        bpm: float,
        duration: float,
        beep_duration_ms: float,
        param_names: list,
        integrality: list,
        fixed_params: Optional[Dict[str, Any]] = None,
        offset_samples: int = 0,
    ):
        self.audio = audio
        self.sample_rate = sample_rate
        self.algorithm = algorithm
        self.bpm = bpm
        self.duration = duration
        self.beep_duration_ms = beep_duration_ms
        self.param_names = param_names
        self.integrality = integrality
        self.fixed_params = fixed_params or {}
        self.offset_samples = offset_samples

    def __call__(self, x: np.ndarray) -> float:
        """Evaluate parameters and return negative score (for minimization)."""
        params = dict(zip(self.param_names, x))
        params.update(self.fixed_params)

        for i, name in enumerate(self.param_names):
            if self.integrality[i]:
                params[name] = int(round(x[i]))

        score, _ = evaluate_params_blind(
            self.audio,
            self.sample_rate,
            self.algorithm,
            self.bpm,
            self.duration,
            self.beep_duration_ms,
            params,
            offset_samples=self.offset_samples,
        )

        return -score


def evaluate_params_blind(
    audio: np.ndarray,
    sample_rate: int,
    algorithm: str,
    bpm: float,
    duration: float,
    beep_duration_ms: float,
    params: Dict[str, Any],
    offset_samples: int = 0,
) -> Tuple[float, Dict[str, float]]:
    """
    Evaluate algorithm with given params using blind metrics.

    Returns (score, metrics_dict).
    """
    cls = ALGORITHMS[algorithm]

    constructor_params = {
        k: v
        for k, v in params.items()
        if k not in ("beep_duration_ms", "time_signature")
    }

    for k in list(constructor_params.keys()):
        if k in INT_PARAMS:
            constructor_params[k] = int(round(constructor_params[k]))

    remover = cls(**constructor_params)

    # Build beat grid with offset: offset_samples + n * beat_period
    beat_period_samples = int((60.0 / bpm) * sample_rate)
    segment_length = len(audio) if audio.ndim == 1 else audio.shape[0]
    beat_positions = offset_samples + np.arange(0, segment_length, beat_period_samples)
    beat_positions = beat_positions[beat_positions < segment_length]

    if audio.ndim == 1:
        processed = remover.process_channel(
            audio, sample_rate, beat_positions, beep_duration_ms
        )
    else:
        processed = audio.copy()
        for ch in range(audio.shape[1]):
            processed[:, ch] = remover.process_channel(
                audio[:, ch], sample_rate, beat_positions, beep_duration_ms
            )

    if audio.ndim > 1:
        audio_mono = audio[:, 0]
        processed_mono = processed[:, 0]
    else:
        audio_mono = audio
        processed_mono = processed

    metrics = evaluate_blind(
        audio_mono, processed_mono, sample_rate, beat_positions, beep_duration_ms
    )
    score = compute_blind_score(metrics)

    return score, metrics


def optimize_differential_evolution(
    audio: np.ndarray,
    sample_rate: int,
    algorithm: str,
    bpm: float,
    duration: float,
    beep_duration_ms: float,
    fixed_params: Optional[Dict[str, Any]] = None,
    max_evaluations: int = 100,
    workers: int = 1,
    verbose: bool = True,
    offset_samples: int = 0,
) -> OptimizationResult:
    """
    Optimize algorithm parameters using differential evolution.
    """
    start_time = time.time()

    cls = ALGORITHMS[algorithm]
    tunable = cls.tunable_params()

    skip_params = set(fixed_params.keys()) if fixed_params else set()
    if algorithm == "spectral":
        skip_params.update({"downbeat_freq", "upbeat_freq"})

    params_to_tune = {k: v for k, v in tunable.items() if k not in skip_params}
    param_names = list(params_to_tune.keys())
    bounds = [(min_val, max_val) for min_val, max_val, _ in params_to_tune.values()]
    integrality = [1 if name in INT_PARAMS else 0 for name in param_names]

    if verbose:
        print(f"\n{'=' * 60}")
        print(f"  OPTIMIZING: {algorithm.upper()}")
        print(f"{'=' * 60}")
        print(f"Parameters: {', '.join(param_names)}")
        print(f"Budget: {max_evaluations} evaluations")
        if fixed_params:
            print(f"Fixed: {fixed_params}")
        print()

    objective = ObjectiveFunction(
        audio=audio,
        sample_rate=sample_rate,
        algorithm=algorithm,
        bpm=bpm,
        duration=duration,
        beep_duration_ms=beep_duration_ms,
        param_names=param_names,
        integrality=integrality,
        fixed_params=fixed_params,
        offset_samples=offset_samples,
    )

    popsize = max(10, 15 - len(param_names))
    maxiter = max(10, max_evaluations // (popsize * len(param_names)))

    result = differential_evolution(
        func=objective,
        bounds=bounds,
        integrality=integrality if any(integrality) else None,
        maxiter=maxiter,
        popsize=popsize,
        mutation=(0.5, 1.0),
        recombination=0.7,
        strategy="best1bin",
        polish=True,
        updating="deferred" if workers != 1 else "immediate",
        workers=workers,
        disp=False,
        atol=0,
        tol=0.01,
    )

    best_params = dict(zip(param_names, result.x))
    if fixed_params:
        best_params.update(fixed_params)

    for i, name in enumerate(param_names):
        if integrality[i]:
            best_params[name] = int(round(result.x[i]))

    final_score, final_metrics = evaluate_params_blind(
        audio,
        sample_rate,
        algorithm,
        bpm,
        duration,
        beep_duration_ms,
        best_params,
        offset_samples=offset_samples,
    )

    elapsed = time.time() - start_time

    if verbose:
        print(f"\n✓ Complete: {result.nfev} evaluations in {elapsed:.1f}s")

    return OptimizationResult(
        algorithm=algorithm,
        best_params=best_params,
        best_score=final_score,
        best_metrics=final_metrics,
        n_evaluations=result.nfev,
        elapsed_seconds=elapsed,
    )


def print_result(result: OptimizationResult):
    """Pretty-print optimization result."""
    print("\n" + "=" * 60)
    print(f"  RESULT: {result.algorithm.upper()}")
    print("=" * 60)

    print("\n📊 Best Parameters:")
    for key, value in result.best_params.items():
        if isinstance(value, float) and not key.endswith("_freq"):
            print(f"  {key}: {value:.2f}")
        else:
            print(f"  {key}: {value}")

    print(f"\n🎯 Score: {result.best_score:.4f}")
    print(f"⏱️  Evaluations: {result.n_evaluations}")
    print(f"⏱️  Time: {result.elapsed_seconds:.1f}s")

    print_blind_metrics(result.best_metrics, "Quality Metrics")


def main():
    parser = argparse.ArgumentParser(
        description="Auto-tune click removal parameters using blind quality metrics",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Auto-tune LPC (default)
    python param_optimizer.py input.wav --bpm 145

    # Auto-tune specific algorithm
    python param_optimizer.py input.wav --bpm 145 --algo janssen

    # Compare all algorithms
    python param_optimizer.py input.wav --bpm 145 --compare-all

    # Spectral (requires beep frequencies)
    python param_optimizer.py input.wav --bpm 145 --algo spectral \\
        --downbeat-freq 1540 --upbeat-freq 1140

    # More evaluations for better results
    python param_optimizer.py input.wav --bpm 145 --max-eval 200

    # Parallel optimization (faster)
    python param_optimizer.py input.wav --bpm 145 --workers -1
        """,
    )

    parser.add_argument("input", help="Audio file with clicks to process")
    parser.add_argument("--bpm", type=float, required=True, help="BPM of the audio")
    parser.add_argument(
        "--duration",
        type=float,
        default=30,
        help="Duration to process in seconds (default: 30)",
    )
    parser.add_argument(
        "--beep-duration",
        type=float,
        default=80,
        help="Estimated beep duration in ms (default: 80)",
    )
    parser.add_argument(
        "--algo",
        choices=list(ALGORITHMS.keys()),
        default="lpc",
        help="Algorithm to optimize (default: lpc)",
    )
    parser.add_argument(
        "--compare-all", action="store_true", help="Optimize and compare all algorithms"
    )
    parser.add_argument(
        "--max-eval", type=int, default=100, help="Maximum evaluations (default: 100)"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Parallel workers (-1=all cores, default: 1)",
    )
    parser.add_argument(
        "--output",
        type=str,
        help="Save results to JSON file (default: logs/optimize_TIMESTAMP.json)",
    )
    parser.add_argument(
        "--logs-dir",
        type=str,
        default="logs",
        help="Directory for output JSON files (default: logs)",
    )

    parser.add_argument(
        "--downbeat-freq",
        type=float,
        default=1547.0,
        help="Downbeat beep frequency for spectral (Hz)",
    )
    parser.add_argument(
        "--upbeat-freq",
        type=float,
        default=1135.0,
        help="Upbeat beep frequency for spectral (Hz)",
    )
    parser.add_argument(
        "--time-sig", type=int, default=4, help="Time signature (beats per measure)"
    )
    parser.add_argument(
        "--start",
        type=float,
        default=0.0,
        help="Start position in seconds for analysis window (default: 0)",
    )
    parser.add_argument(
        "--click-offset",
        type=float,
        default=None,
        help="Manual click offset in ms (default: auto-detect)",
    )

    args = parser.parse_args()

    print(f"Loading audio: {args.input}")
    sample_rate, audio, _ = load_audio(args.input)

    start_samples = int(args.start * sample_rate)
    end_samples = start_samples + int(args.duration * sample_rate)
    if audio.ndim == 1:
        audio = audio[start_samples:end_samples]
    else:
        audio = audio[start_samples:end_samples, :]

    print(f"Sample rate: {sample_rate} Hz")
    print(f"Start: {args.start:.1f}s")
    print(f"Duration: {args.duration:.1f}s")
    print(f"BPM: {args.bpm}")

    beat_period_ms = (60.0 / args.bpm) * 1000.0
    if args.click_offset is not None:
        offset_ms = args.click_offset % beat_period_ms
        print(
            f"Click offset: {offset_ms:.1f} ms (manual, period {beat_period_ms:.1f} ms)"
        )
    else:
        max_offset_detection_seconds = 10.0
        offset_detection_samples = min(
            len(audio) if audio.ndim == 1 else audio.shape[0],
            int(max_offset_detection_seconds * sample_rate),
        )
        offset_audio = (
            audio[:offset_detection_samples]
            if audio.ndim == 1
            else audio[:offset_detection_samples, :]
        )
        offset_ms, beat_period_ms = detect_click_offset(
            offset_audio, sample_rate, args.bpm
        )
        print(
            f"Click offset: {offset_ms:.1f} ms (auto-detected, period {beat_period_ms:.1f} ms)"
        )

    offset_samples = int((offset_ms / 1000.0) * sample_rate)

    spectral_params = {
        "downbeat_freq": args.downbeat_freq,
        "upbeat_freq": args.upbeat_freq,
        "time_signature": args.time_sig,
    }

    results = []

    if args.compare_all:
        print("\n" + "#" * 60)
        print("#  COMPARING ALL ALGORITHMS")
        print("#" * 60)

        for algo in ALGORITHMS.keys():
            fixed = spectral_params if algo == "spectral" else None

            result = optimize_differential_evolution(
                audio,
                sample_rate,
                algo,
                args.bpm,
                args.duration,
                args.beep_duration,
                fixed_params=fixed,
                max_evaluations=args.max_eval,
                workers=args.workers,
                verbose=True,
                offset_samples=offset_samples,
            )
            results.append(result)
            print_result(result)

        results.sort(key=lambda r: r.best_score, reverse=True)

        print(f"\n{'=' * 60}")
        print("  FINAL RANKING")
        print(f"{'=' * 60}\n")
        print(f"{'Rank':<5} {'Algorithm':<12} {'Score':<10} {'Evals':<8} {'Time':<10}")
        print("-" * 50)
        for i, r in enumerate(results, 1):
            print(
                f"{i:<5} {r.algorithm:<12} {r.best_score:>8.4f}  "
                f"{r.n_evaluations:>6}   {r.elapsed_seconds:>8.1f}s"
            )

        print(
            f"\n🏆 Winner: {results[0].algorithm.upper()} (score: {results[0].best_score:.4f})"
        )

    else:
        fixed = spectral_params if args.algo == "spectral" else None

        result = optimize_differential_evolution(
            audio,
            sample_rate,
            args.algo,
            args.bpm,
            args.duration,
            args.beep_duration,
            fixed_params=fixed,
            max_evaluations=args.max_eval,
            workers=args.workers,
            verbose=True,
            offset_samples=offset_samples,
        )
        results.append(result)
        print_result(result)

    if results:
        if args.output:
            output_path = args.output
        else:
            os.makedirs(args.logs_dir, exist_ok=True)
            output_path = os.path.join(
                args.logs_dir,
                f"optimize_{datetime.now().strftime('%Y%m%d-%H%M%S')}.json",
            )

        output_data = {
            "timestamp": datetime.now().isoformat(),
            "input_file": args.input,
            "settings": {
                "bpm": args.bpm,
                "start": args.start,
                "duration": args.duration,
                "beep_duration_ms": args.beep_duration,
                "click_offset_ms": offset_ms,
                "beat_period_ms": beat_period_ms,
            },
            "results": [
                {
                    "algorithm": r.algorithm,
                    "best_params": r.best_params,
                    "best_score": r.best_score,
                    "best_metrics": r.best_metrics,
                    "n_evaluations": r.n_evaluations,
                    "elapsed_seconds": r.elapsed_seconds,
                }
                for r in results
            ],
        }
        with open(output_path, "w") as f:
            json.dump(output_data, f, indent=2)
        print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
