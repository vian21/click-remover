#!/usr/bin/env python3
"""
Janssen Click Remover - Time-Frequency Domain Inpainting

Based on "Janssen 2.0: Audio Inpainting in the Time-frequency Domain"
by Mokrý, Balušík, Rajmic (EUSIPCO 2025)
"""

import argparse
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
from scipy.linalg import solve_toeplitz
from scipy.signal import stft, istft

from click_remover import (
    ClickRemover,
    ClickRemoverParams,
    get_beat_times,
)


@dataclass
class JanssenParams(ClickRemoverParams):
    ar_order: int = 128
    outer_iterations: int = 5
    n_fft: int = 1024
    hop_length: int = 256
    freq_bandwidth: float = 100.0
    attenuation_db: float = 30.0
    # For frequency-targeted mode
    downbeat_freq: float = 0.0
    upbeat_freq: float = 0.0
    time_signature: int = 4


def lpc_coefficients_fast(signal: np.ndarray, order: int) -> np.ndarray:
    n = len(signal)
    if n < order + 1:
        return np.array([1.0] + [0.0] * order)

    fft_size = 1 << (2 * n - 1).bit_length()
    X = np.fft.rfft(signal, fft_size)
    r = np.fft.irfft(X * np.conj(X), fft_size)[: order + 1].real / n

    if r[0] <= 1e-10:
        return np.array([1.0] + [0.0] * order)

    try:
        a_coeffs = solve_toeplitz(r[:order], -r[1 : order + 1])
        return np.concatenate([[1.0], a_coeffs])
    except Exception:
        return np.array([1.0] + [0.0] * order)


def ar_extrapolate_forward(
    signal: np.ndarray, ar_coef: np.ndarray, n_predict: int
) -> np.ndarray:
    p = len(ar_coef) - 1
    result = np.zeros(n_predict)
    history = (
        signal[-p:].copy() if len(signal) >= p else np.pad(signal, (p - len(signal), 0))
    )

    for i in range(n_predict):
        pred = -np.dot(ar_coef[1:], history[::-1])
        result[i] = pred
        history = np.roll(history, -1)
        history[-1] = pred

    return result


def ar_extrapolate_backward(
    signal: np.ndarray, ar_coef: np.ndarray, n_predict: int
) -> np.ndarray:
    return ar_extrapolate_forward(signal[::-1], ar_coef, n_predict)[::-1]


def create_frequency_mask(
    freqs: np.ndarray, target_freq: float, bandwidth: float, attenuation_db: float
) -> np.ndarray:
    n_bins = len(freqs)
    mask = np.ones(n_bins)

    if target_freq <= 0:
        return mask

    min_gain = 10 ** (-attenuation_db / 20)

    half_bw = bandwidth / 2
    low_freq = target_freq - half_bw
    high_freq = target_freq + half_bw
    bin_width = freqs[1] - freqs[0] if len(freqs) > 1 else 1.0
    fade_hz = 3 * bin_width

    for i, f in enumerate(freqs):
        if low_freq <= f <= high_freq:
            mask[i] = min_gain
        elif low_freq - fade_hz <= f < low_freq:
            dist = (low_freq - f) / fade_hz
            mask[i] = min_gain + (1 - min_gain) * dist
        elif high_freq < f <= high_freq + fade_hz:
            dist = (f - high_freq) / fade_hz
            mask[i] = min_gain + (1 - min_gain) * dist

    return mask


def attenuate_frequency_band(
    signal: np.ndarray,
    sample_rate: int,
    gap_start: int,
    gap_end: int,
    target_freq: float,
    bandwidth: float,
    attenuation_db: float,
    n_fft: int = 1024,
) -> np.ndarray:
    if target_freq <= 0:
        return signal

    n = len(signal)
    result = signal.copy()

    region_start = max(0, gap_start - n_fft)
    region_end = min(n, gap_end + n_fft)
    region = signal[region_start:region_end]

    hop_length = n_fft // 4
    f, t, Zxx = stft(region, fs=sample_rate, nperseg=n_fft, noverlap=n_fft - hop_length)

    mask = create_frequency_mask(f, target_freq, bandwidth, attenuation_db)

    gap_time_start = (gap_start - region_start) / sample_rate
    gap_time_end = (gap_end - region_start) / sample_rate

    for i, time_val in enumerate(t):
        if gap_time_start - 0.01 <= time_val <= gap_time_end + 0.01:
            Zxx[:, i] *= mask

    _, filtered_region = istft(
        Zxx, fs=sample_rate, nperseg=n_fft, noverlap=n_fft - hop_length
    )

    if len(filtered_region) >= region_end - region_start:
        result[region_start:region_end] = filtered_region[: region_end - region_start]

    return result


def janssen_inpaint_gap(
    signal: np.ndarray,
    gap_start: int,
    gap_end: int,
    params: JanssenParams,
    sample_rate: int = 48000,
    target_freq: float = 0.0,
) -> np.ndarray:
    n = len(signal)
    gap_len = gap_end - gap_start

    if gap_len <= 0:
        return signal

    result = signal.copy()

    if target_freq > 0:
        result = attenuate_frequency_band(
            result,
            sample_rate,
            gap_start,
            gap_end,
            target_freq,
            params.freq_bandwidth,
            params.attenuation_db,
            params.n_fft,
        )

    ctx_before = result[max(0, gap_start - params.ar_order * 2) : gap_start]
    ctx_after = result[gap_end : min(n, gap_end + params.ar_order * 2)]

    if len(ctx_before) < params.ar_order // 2 or len(ctx_after) < params.ar_order // 2:
        return result

    context = np.concatenate([ctx_before, ctx_after])
    ar_coef = lpc_coefficients_fast(context, params.ar_order)

    pred_forward = ar_extrapolate_forward(ctx_before, ar_coef, gap_len)
    pred_backward = ar_extrapolate_backward(ctx_after, ar_coef, gap_len)

    blend = np.linspace(0, 1, gap_len)
    blended = pred_forward * (1 - blend) + pred_backward * blend

    region_start = max(0, gap_start - params.n_fft)
    region_end = min(n, gap_end + params.n_fft)

    for iteration in range(params.outer_iterations):
        result[gap_start:gap_end] = blended
        region = result[region_start:region_end].copy()

        _, _, Zxx = stft(
            region, nperseg=params.n_fft, noverlap=params.n_fft - params.hop_length
        )

        mag = np.abs(Zxx)
        phase = np.angle(Zxx)

        if mag.shape[1] >= 3:
            mag_smooth = mag.copy()
            mag_smooth[:, 1:-1] = (mag[:, :-2] + mag[:, 1:-1] + mag[:, 2:]) / 3
            Zxx_smooth = mag_smooth * np.exp(1j * phase)
        else:
            Zxx_smooth = Zxx

        _, region_new = istft(
            Zxx_smooth, nperseg=params.n_fft, noverlap=params.n_fft - params.hop_length
        )

        gap_in_region_start = gap_start - region_start
        gap_in_region_end = gap_end - region_start

        if gap_in_region_end <= len(region_new) and gap_in_region_start >= 0:
            reconstructed_gap = region_new[gap_in_region_start:gap_in_region_end]

            if len(reconstructed_gap) == gap_len:
                alpha = 0.3
                blended = (1 - alpha) * blended + alpha * reconstructed_gap

        if iteration < params.outer_iterations - 1:
            updated_ctx = np.concatenate(
                [
                    result[max(0, gap_start - params.ar_order) : gap_start],
                    blended,
                    result[gap_end : min(n, gap_end + params.ar_order)],
                ]
            )
            if len(updated_ctx) > params.ar_order * 2:
                ar_coef = lpc_coefficients_fast(updated_ctx, params.ar_order)

    result[gap_start:gap_end] = blended

    # Crossfade at boundaries
    fade_len = min(32, gap_len // 4, gap_start, n - gap_end)
    if fade_len > 1:
        fade_in = np.linspace(0, 1, fade_len)
        fade_out = np.linspace(1, 0, fade_len)

        result[gap_start : gap_start + fade_len] = (
            signal[gap_start : gap_start + fade_len] * fade_out
            + result[gap_start : gap_start + fade_len] * fade_in
        )

        result[gap_end - fade_len : gap_end] = (
            result[gap_end - fade_len : gap_end] * fade_out
            + signal[gap_end - fade_len : gap_end] * fade_in
        )

    return result


class JanssenClickRemover(ClickRemover):
    def __init__(
        self,
        ar_order: int = 128,
        outer_iterations: int = 5,
        n_fft: int = 1024,
        hop_length: int = 256,
        freq_bandwidth: float = 100.0,
        attenuation_db: float = 30.0,
        downbeat_freq: float = 0.0,
        upbeat_freq: float = 0.0,
        time_signature: int = 4,
    ):
        self.params = JanssenParams(
            ar_order=ar_order,
            outer_iterations=outer_iterations,
            n_fft=n_fft,
            hop_length=hop_length,
            freq_bandwidth=freq_bandwidth,
            attenuation_db=attenuation_db,
            downbeat_freq=downbeat_freq,
            upbeat_freq=upbeat_freq,
            time_signature=time_signature,
        )
        self._sample_rate = 48000  # Will be set during processing

    def process_channel(
        self,
        channel: np.ndarray,
        sample_rate: int,
        beat_positions: np.ndarray,
        beep_duration_ms: float,
    ) -> np.ndarray:
        self._sample_rate = sample_rate
        beep_duration_samples = int(beep_duration_ms / 1000.0 * sample_rate)
        result = channel.copy()
        n = len(channel)

        use_freq_targeting = (
            self.params.downbeat_freq > 0 or self.params.upbeat_freq > 0
        )

        if use_freq_targeting:
            duration_seconds = len(channel) / sample_rate
            beat_times, is_downbeat = get_beat_times(
                60.0 * sample_rate / (beat_positions[1] - beat_positions[0])
                if len(beat_positions) > 1
                else 120.0,
                duration_seconds,
                self.params.time_signature,
            )

            for i, (beat_time, is_down) in enumerate(zip(beat_times, is_downbeat)):
                gap_start = int(beat_time * sample_rate)
                gap_end = min(gap_start + beep_duration_samples, n)

                if gap_start >= n:
                    continue

                target_freq = (
                    self.params.downbeat_freq if is_down else self.params.upbeat_freq
                )
                result = janssen_inpaint_gap(
                    result, gap_start, gap_end, self.params, sample_rate, target_freq
                )
        else:
            for beat_pos in beat_positions:
                if beat_pos >= n:
                    break
                gap_start = int(beat_pos)
                gap_end = min(gap_start + beep_duration_samples, n)
                result = janssen_inpaint_gap(
                    result, gap_start, gap_end, self.params, sample_rate
                )

        return result

    def get_params(self) -> JanssenParams:
        return self.params

    def set_params(self, **kwargs):
        for key, value in kwargs.items():
            if hasattr(self.params, key):
                setattr(self.params, key, value)

    @classmethod
    def tunable_params(cls) -> Dict[str, Tuple[float, float, float]]:
        return {
            "beep_duration_ms": (50.0, 300.0, 80.0),
            "ar_order": (32, 512, 128),
            "outer_iterations": (1, 20, 5),
            "n_fft": (256, 4096, 1024),
            "hop_length": (64, 1024, 256),
            "freq_bandwidth": (20.0, 500.0, 100.0),
            "attenuation_db": (10.0, 60.0, 30.0),
        }

    @classmethod
    def name(cls) -> str:
        return "janssen"


def main():
    defaults = JanssenParams()

    parser = argparse.ArgumentParser(
        description="Remove metronome beeps using Janssen-TF algorithm",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example:
    python remove_metronome_janssen_tf.py input.wav output.wav \\
        --bpm 145 --time-sig 3 \\
        --downbeat-freq 1540 --upbeat-freq 1140
        """,
    )
    parser.add_argument("input", help="Input WAV file")
    parser.add_argument("output", help="Output WAV file")
    parser.add_argument(
        "--bpm", type=float, default=145, help="Beats per minute (default: 145)"
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=60,
        help="Duration to process in seconds (default: 60)",
    )
    parser.add_argument(
        "--time-sig",
        type=int,
        default=defaults.time_signature,
        help=f"Time signature, beats per bar (default: {defaults.time_signature}). Used for downbeat/upbeat distinction",
    )
    parser.add_argument(
        "--downbeat-freq",
        type=float,
        default=defaults.downbeat_freq,
        help=f"Downbeat beep frequency in Hz (default: {defaults.downbeat_freq} = disabled). Set to 0 to disable frequency targeting",
    )
    parser.add_argument(
        "--upbeat-freq",
        type=float,
        default=defaults.upbeat_freq,
        help=f"Upbeat beep frequency in Hz (default: {defaults.upbeat_freq} = disabled). Set same as downbeat if beep pitch is constant",
    )
    parser.add_argument(
        "--beep-duration",
        type=float,
        default=80,
        help="Beep duration in ms (default: 80). Too short = incomplete removal. Too long = damages surrounding audio",
    )
    parser.add_argument(
        "--bandwidth",
        type=float,
        default=defaults.freq_bandwidth,
        help=f"Frequency bandwidth to attenuate in Hz (default: {defaults.freq_bandwidth}). Wider = removes more beep but may damage nearby music",
    )
    parser.add_argument(
        "--attenuation",
        type=float,
        default=defaults.attenuation_db,
        help=f"Attenuation amount in dB (default: {defaults.attenuation_db}). Higher = more suppression but may create holes in spectrum",
    )
    parser.add_argument(
        "--ar-order",
        type=int,
        default=defaults.ar_order,
        help=f"AR model order (default: {defaults.ar_order}). Higher = captures complex tonal content. Lower = faster, works for simpler signals",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=defaults.outer_iterations,
        help=f"Inpainting iterations (default: {defaults.outer_iterations}). More = better convergence but diminishing returns. Too few = incomplete reconstruction",
    )
    parser.add_argument("--quiet", action="store_true", help="Suppress progress output")

    args = parser.parse_args()

    remover = JanssenClickRemover(
        ar_order=args.ar_order,
        outer_iterations=args.iterations,
        freq_bandwidth=args.bandwidth,
        attenuation_db=args.attenuation,
        downbeat_freq=args.downbeat_freq,
        upbeat_freq=args.upbeat_freq,
        time_signature=args.time_sig,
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
