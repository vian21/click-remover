#!/usr/bin/env python3
"""
LPC Click Remover - Linear Prediction Coefficient Method

Based on "Audio Click Removal Using Linear Prediction" by Knapp & Bashir.
"""

import argparse
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
from scipy.linalg import solve_toeplitz
from scipy.signal import lfilter

from click_remover import (
    ClickRemover,
    ClickRemoverParams,
)


@dataclass
class LPCParams(ClickRemoverParams):
    lpc_order: int = 512
    pre_window: int = 4000
    post_extension: int = 2048


def compute_lpc(signal: np.ndarray, order: int) -> np.ndarray:
    n = len(signal)
    if n <= order:
        return np.array([1.0] + [0.0] * order)

    r = np.correlate(signal, signal, mode="full")
    r = r[n - 1 :]

    try:
        a = solve_toeplitz((r[:order], r[:order]), -r[1 : order + 1])
        return np.concatenate([[1.0], a])
    except Exception:
        return np.array([1.0] + [0.0] * order)


def remove_beep_lpc(
    audio_channel: np.ndarray,
    beat_pos: int,
    beep_duration_samples: int,
    params: LPCParams,
) -> np.ndarray:
    beep_start = max(0, beat_pos - int(beep_duration_samples * 0.1))
    beep_end = beep_start + beep_duration_samples

    window_start = max(0, beep_start - params.pre_window)
    window_end = min(len(audio_channel), beep_end + params.post_extension)

    if window_end - window_start < params.lpc_order + beep_duration_samples:
        return audio_channel

    if window_start < params.lpc_order:
        return audio_channel

    window = audio_channel[window_start:window_end].copy()

    rel_beep_start = beep_start - window_start
    rel_beep_end = beep_end - window_start

    clean_samples = window[:rel_beep_start]
    if len(clean_samples) < params.lpc_order + 1:
        return audio_channel

    try:
        lpc_coeffs = compute_lpc(clean_samples, params.lpc_order)
    except Exception:
        return audio_channel

    whitened = np.asarray(lfilter(lpc_coeffs, [1.0], window)).flatten()

    replacement_length = rel_beep_end - rel_beep_start + params.post_extension
    source_start = params.lpc_order

    if source_start + replacement_length > rel_beep_start:
        replacement_length = rel_beep_start - source_start
        if replacement_length <= 0:
            return audio_channel

    replacement_region = whitened[source_start : source_start + replacement_length]

    dest_start = rel_beep_start + params.lpc_order
    dest_end = dest_start + replacement_length

    if dest_end <= len(whitened):
        whitened[dest_start:dest_end] = replacement_region

    restored = np.asarray(lfilter([1.0], lpc_coeffs, whitened)).flatten()

    copy_start = params.lpc_order
    copy_end = len(window) - params.lpc_order

    if copy_end > copy_start:
        audio_channel[window_start + copy_start : window_start + copy_end] = restored[
            copy_start:copy_end
        ]

    return audio_channel


class LPCClickRemover(ClickRemover):
    def __init__(
        self, lpc_order: int = 512, pre_window: int = 4000, post_extension: int = 2048
    ):
        self.params = LPCParams(
            lpc_order=lpc_order, pre_window=pre_window, post_extension=post_extension
        )

    def process_channel(
        self,
        channel: np.ndarray,
        sample_rate: int,
        beat_positions: np.ndarray,
        beep_duration_ms: float,
    ) -> np.ndarray:
        beep_duration_samples = int(beep_duration_ms / 1000.0 * sample_rate)
        result = channel.copy()

        for beat_pos in beat_positions:
            if beat_pos >= len(result):
                break
            result = remove_beep_lpc(
                result, beat_pos, beep_duration_samples, self.params
            )

        return result

    def get_params(self) -> LPCParams:
        return self.params

    def set_params(self, **kwargs):
        for key, value in kwargs.items():
            if hasattr(self.params, key):
                setattr(self.params, key, value)

    @classmethod
    def tunable_params(cls) -> Dict[str, Tuple[float, float, float]]:
        return {
            "beep_duration_ms": (50.0, 300.0, 80.0),
            "lpc_order": (128, 1024, 512),
            "pre_window": (1000, 8000, 4000),
            "post_extension": (512, 4096, 2048),
        }

    @classmethod
    def name(cls) -> str:
        return "lpc"


def main():
    defaults = LPCParams()

    parser = argparse.ArgumentParser(
        description="Remove metronome beeps from audio using LPC method"
    )
    parser.add_argument("input", help="Input WAV file")
    parser.add_argument("output", help="Output WAV file")
    parser.add_argument(
        "--bpm", type=float, default=145, help="Beats per minute (default: 145)"
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=570,
        help="Duration to process in seconds (default: 570 = 9:30)",
    )
    parser.add_argument(
        "--beep-duration",
        type=float,
        default=80,
        help="Beep duration in ms (default: 80). Too short = incomplete removal. Too long = damages surrounding audio",
    )
    parser.add_argument(
        "--lpc-order",
        type=int,
        default=defaults.lpc_order,
        help=f"LPC model order (default: {defaults.lpc_order}). Higher = captures more spectral detail but may overfit. Lower = smoother but may sound muffled",
    )
    parser.add_argument(
        "--pre-window",
        type=int,
        default=defaults.pre_window,
        help=f"Context samples before beep (default: {defaults.pre_window}). More = better prediction but slower. Too few = reconstruction sounds unnatural",
    )
    parser.add_argument(
        "--post-extension",
        type=int,
        default=defaults.post_extension,
        help=f"Blend samples after beep (default: {defaults.post_extension}). More = smoother transition. Too few = audible discontinuity at edges",
    )
    parser.add_argument("--quiet", action="store_true", help="Suppress progress output")

    args = parser.parse_args()

    remover = LPCClickRemover(
        lpc_order=args.lpc_order,
        pre_window=args.pre_window,
        post_extension=args.post_extension,
    )

    remover.process_file(
        args.input,
        args.output,
        args.bpm,
        args.duration,
        args.beep_duration,
        verbose=not args.quiet,
    )


if __name__ == "__main__":
    main()
