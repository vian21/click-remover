#!/usr/bin/env python3
"""
Spectral Click Remover - Frequency-Targeted Spectral Subtraction

Attenuates specific frequency bands where the metronome beep exists,
leaving the underlying music intact.
"""

import argparse
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
from scipy.signal import stft, istft

from click_remover import (
    ClickRemover,
    ClickRemoverParams,
    get_beat_times,
)


@dataclass
class SpectralParams(ClickRemoverParams):
    n_fft: int = 2048
    hop_length: int = 512
    freq_bandwidth: float = 100.0
    attenuation_db: float = 40.0
    fade_bins: int = 3
    downbeat_freq: float = 1547.0
    upbeat_freq: float = 1135.0
    time_signature: int = 4


def create_frequency_mask(
    freqs: np.ndarray,
    target_freq: float,
    bandwidth: float,
    fade_bins: int,
    attenuation_db: float,
) -> np.ndarray:
    n_bins = len(freqs)
    mask = np.ones(n_bins)

    min_gain = 10 ** (-attenuation_db / 20)

    half_bw = bandwidth / 2
    low_freq = target_freq - half_bw
    high_freq = target_freq + half_bw
    bin_width = freqs[1] - freqs[0] if len(freqs) > 1 else 1.0
    fade_hz = fade_bins * bin_width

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


class SpectralClickRemover(ClickRemover):
    def __init__(
        self,
        n_fft: int = 2048,
        hop_length: int = 512,
        freq_bandwidth: float = 100.0,
        attenuation_db: float = 40.0,
        fade_bins: int = 3,
        downbeat_freq: float = 1547.0,
        upbeat_freq: float = 1135.0,
        time_signature: int = 4,
    ):
        self.params = SpectralParams(
            n_fft=n_fft,
            hop_length=hop_length,
            freq_bandwidth=freq_bandwidth,
            attenuation_db=attenuation_db,
            fade_bins=fade_bins,
            downbeat_freq=downbeat_freq,
            upbeat_freq=upbeat_freq,
            time_signature=time_signature,
        )

    def process_channel(
        self,
        channel: np.ndarray,
        sample_rate: int,
        beat_positions: np.ndarray,
        beep_duration_ms: float,
    ) -> np.ndarray:
        n = len(channel)
        params = self.params

        f, t, Zxx = stft(
            channel,
            fs=sample_rate,
            nperseg=params.n_fft,
            noverlap=params.n_fft - params.hop_length,
        )

        downbeat_mask = create_frequency_mask(
            f,
            params.downbeat_freq,
            params.freq_bandwidth,
            params.fade_bins,
            params.attenuation_db,
        )
        upbeat_mask = create_frequency_mask(
            f,
            params.upbeat_freq,
            params.freq_bandwidth,
            params.fade_bins,
            params.attenuation_db,
        )

        beep_duration_sec = beep_duration_ms / 1000.0
        time_resolution = t[1] - t[0] if len(t) > 1 else params.hop_length / sample_rate
        beep_frames = int(np.ceil(beep_duration_sec / time_resolution))

        Zxx_filtered = Zxx.copy()

        # Calculate BPM from beat positions
        if len(beat_positions) > 1:
            bpm = 60.0 * sample_rate / (beat_positions[1] - beat_positions[0])
        else:
            bpm = 120.0

        duration_seconds = len(channel) / sample_rate
        beat_times, is_downbeat = get_beat_times(
            bpm, duration_seconds, params.time_signature
        )

        for beat_time, is_down in zip(beat_times, is_downbeat):
            frame_idx = int(beat_time / time_resolution)

            if frame_idx >= len(t):
                continue

            mask = downbeat_mask if is_down else upbeat_mask

            for j in range(beep_frames + 2):
                target_frame = frame_idx + j
                if target_frame >= Zxx_filtered.shape[1]:
                    break

                # Envelope for smooth transitions
                if j == 0:
                    envelope = 0.5
                elif j == beep_frames + 1:
                    envelope = 0.5
                else:
                    envelope = 1.0

                effective_mask = 1.0 - envelope * (1.0 - mask)
                Zxx_filtered[:, target_frame] *= effective_mask

        _, result = istft(
            Zxx_filtered,
            fs=sample_rate,
            nperseg=params.n_fft,
            noverlap=params.n_fft - params.hop_length,
        )

        if len(result) > n:
            result = result[:n]
        elif len(result) < n:
            result = np.pad(result, (0, n - len(result)))

        return result

    def get_params(self) -> SpectralParams:
        return self.params

    def set_params(self, **kwargs):
        for key, value in kwargs.items():
            if hasattr(self.params, key):
                setattr(self.params, key, value)

    @classmethod
    def tunable_params(cls) -> Dict[str, Tuple[float, float, float]]:
        return {
            "beep_duration_ms": (50.0, 300.0, 80.0),
            "freq_bandwidth": (20.0, 500.0, 100.0),
            "attenuation_db": (10.0, 60.0, 40.0),
            "n_fft": (512, 8192, 2048),
            "hop_length": (128, 2048, 512),
            "downbeat_freq": (200.0, 4000.0, 1547.0),
            "upbeat_freq": (200.0, 4000.0, 1135.0),
        }

    @classmethod
    def name(cls) -> str:
        return "spectral"


def main():
    defaults = SpectralParams()

    parser = argparse.ArgumentParser(
        description="Remove metronome beeps using frequency-targeted spectral subtraction",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example:
    python remove_metronome_spectral.py input.wav output.wav \\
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
        help=f"Downbeat beep frequency in Hz (default: {defaults.downbeat_freq}). Must match actual beep pitch for effective removal",
    )
    parser.add_argument(
        "--upbeat-freq",
        type=float,
        default=defaults.upbeat_freq,
        help=f"Upbeat beep frequency in Hz (default: {defaults.upbeat_freq}). Set same as downbeat if beep pitch is constant",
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
        help=f"Frequency bandwidth to attenuate in Hz (default: {defaults.freq_bandwidth}). Wider = removes more beep but may damage nearby music content",
    )
    parser.add_argument(
        "--attenuation",
        type=float,
        default=defaults.attenuation_db,
        help=f"Attenuation amount in dB (default: {defaults.attenuation_db}). Higher = more suppression. Too high may create unnatural holes in spectrum",
    )
    parser.add_argument("--quiet", action="store_true", help="Suppress progress output")

    args = parser.parse_args()

    remover = SpectralClickRemover(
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
