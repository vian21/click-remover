#!/usr/bin/env python3
"""
Click Remover Base Class and Utilities

Abstract base class for audio click/metronome removal algorithms.
Provides common audio I/O, beat position calculation, and processing interface.
"""

from abc import ABC, abstractmethod
import argparse
from dataclasses import dataclass
from typing import Tuple, List, Dict, Any, Optional

import numpy as np
import scipy.io.wavfile as wav
from scipy.signal import correlation_lags


@dataclass
class ClickRemoverParams:
    """Base parameters shared by all click removers."""

    beep_duration_ms: float = 80.0

    def to_dict(self) -> Dict[str, Any]:
        """Convert params to dictionary."""
        return {k: v for k, v in self.__dict__.items()}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ClickRemoverParams":
        """Create params from dictionary."""
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def load_audio(filepath: str) -> Tuple[int, np.ndarray, np.dtype]:
    """
    Load audio file and convert to float64 [-1, 1].

    Returns:
        (sample_rate, audio_data, original_dtype)
    """
    sample_rate, audio = wav.read(filepath)
    original_dtype = audio.dtype

    if audio.dtype == np.int16:
        audio = audio.astype(np.float64) / 32768.0
    elif audio.dtype == np.int32:
        audio = audio.astype(np.float64) / 2147483648.0
    elif audio.dtype == np.uint8:
        audio = (audio.astype(np.float64) - 128) / 128.0
    elif audio.dtype != np.float64:
        audio = audio.astype(np.float64)

    return sample_rate, audio, original_dtype


def save_audio(
    filepath: str, sample_rate: int, audio: np.ndarray, original_dtype: np.dtype
):
    """Save audio file, converting back to original dtype."""
    audio = np.clip(audio, -1.0, 1.0)

    if original_dtype == np.int16:
        audio = (audio * 32767).astype(np.int16)
    elif original_dtype == np.int32:
        audio = (audio * 2147483647).astype(np.int32)
    elif original_dtype == np.uint8:
        audio = ((audio + 1) * 127.5).astype(np.uint8)

    wav.write(filepath, sample_rate, audio)


def get_beat_positions(
    sample_rate: int,
    bpm: float,
    duration_seconds: float,
    offset_samples: int = 0,
) -> np.ndarray:
    """
    Calculate beat positions in samples with optional offset.

    Args:
        sample_rate: Sample rate in Hz
        bpm: Beats per minute
        duration_seconds: Duration of audio segment to process
        offset_samples: Offset in samples from start of audio to first beat

    Returns:
        Array of beat positions in samples
    """
    beat_period_samples = int((60.0 / bpm) * sample_rate)
    total_samples = int(duration_seconds * sample_rate)
    return offset_samples + np.arange(0, total_samples, beat_period_samples)


def get_beat_times(
    bpm: float, duration_seconds: float, time_signature: int = 4
) -> Tuple[List[float], List[bool]]:
    """
    Calculate beat times with downbeat detection.

    Returns:
        (times_in_seconds, is_downbeat_flags)
    """
    beat_period = 60.0 / bpm
    times = []
    is_downbeat = []

    t = 0.0
    beat_in_measure = 0
    while t < duration_seconds:
        times.append(t)
        is_downbeat.append(beat_in_measure == 0)
        t += beat_period
        beat_in_measure = (beat_in_measure + 1) % time_signature

    return times, is_downbeat


def detect_click_offset(
    audio: np.ndarray,
    sample_rate: int,
    bpm: float,
    hop_length: int = 256,
    highpass_freq: Optional[float] = 1000.0,
) -> Tuple[float, float]:
    """
    Auto-detect click/metronome offset using cross-correlation.

    Uses onset strength envelope (spectral flux) correlated against a
    synthetic pulse train at the known BPM. Returns offset wrapped to
    [0, beat_period_ms) representing the phase within one beat.

    Args:
        audio: Audio array (1D mono or 2D stereo, will use first channel)
        sample_rate: Sample rate in Hz
        bpm: Known beats per minute
        hop_length: STFT hop length (default 256, ~11ms at 22kHz)
        highpass_freq: Optional highpass cutoff to isolate beeps from bass/drums

    Returns:
        (offset_ms, beat_period_ms) - offset in [0, beat_period_ms)
    """
    from scipy.signal import butter, sosfilt
    from scipy.fft import rfft, irfft

    # Use first channel if stereo
    if audio.ndim > 1:
        audio = audio[:, 0]

    # Optional highpass filter to isolate beeps from drums/bass
    if highpass_freq is not None and highpass_freq > 0:
        nyquist = sample_rate / 2
        if highpass_freq < nyquist:
            sos = butter(4, highpass_freq / nyquist, btype="high", output="sos")
            audio = sosfilt(sos, audio)

    # Compute onset strength envelope via spectral flux
    onset_env = _compute_onset_envelope(audio, sample_rate, hop_length)

    # Generate synthetic pulse train at known BPM
    env_sample_rate = sample_rate / hop_length
    beat_period_frames = env_sample_rate * (60.0 / bpm)
    reference = _generate_pulse_train(len(onset_env), beat_period_frames)

    # Zero-mean both signals (critical for proper correlation)
    onset_env = onset_env - np.mean(onset_env)
    reference = reference - np.mean(reference)

    # FFT cross-correlation
    n = len(onset_env) + len(reference) - 1
    n_fft = 1 << (n - 1).bit_length()  # Next power of 2

    fft_onset = rfft(onset_env, n_fft)
    fft_ref = rfft(reference, n_fft)
    correlation = irfft(fft_onset * np.conj(fft_ref), n_fft)[:n]

    # Find peak with parabolic interpolation for sub-frame precision
    lags = correlation_lags(len(onset_env), len(reference), mode="full")
    peak_idx = np.argmax(correlation)
    refined_lag = _parabolic_interpolation(correlation, peak_idx)

    # Convert lag to offset in milliseconds
    lag_frames = lags[int(peak_idx)] + (refined_lag - peak_idx)
    offset_seconds = lag_frames / env_sample_rate

    # Beat period in ms
    beat_period_ms = (60.0 / bpm) * 1000.0

    # Wrap offset to [0, beat_period_ms) - phase within one beat
    offset_ms = (offset_seconds * 1000.0) % beat_period_ms

    return offset_ms, beat_period_ms


def _compute_onset_envelope(
    audio: np.ndarray, sample_rate: int, hop_length: int
) -> np.ndarray:
    """
    Compute onset strength envelope using spectral flux.

    Spectral flux measures positive energy increase across frequency bins,
    making it robust against steady-state signals like drones or sustained notes.
    """
    from scipy.signal import stft

    n_fft = 2048

    # Compute STFT magnitude
    _, _, Zxx = stft(
        audio,
        fs=sample_rate,
        nperseg=n_fft,
        noverlap=n_fft - hop_length,
        window="hann",
    )
    magnitude = np.abs(Zxx)

    # Spectral flux: half-wave rectified difference
    flux = np.maximum(0, np.diff(magnitude, axis=1))
    onset_env = np.sum(flux, axis=0)

    # Apply median filtering for smoothing
    from scipy.ndimage import median_filter

    onset_env = median_filter(onset_env, size=3)

    return onset_env


def _generate_pulse_train(length: int, period_frames: float) -> np.ndarray:
    """
    Generate synthetic pulse train with Gaussian-shaped impulses.

    Using Gaussian impulses (rather than Dirac deltas) provides tolerance
    for slight timing jitter in the onset envelope.
    """
    pulse = np.zeros(length)
    beat_indices = np.arange(0, length, period_frames)
    beat_indices = np.round(beat_indices).astype(int)
    beat_indices = beat_indices[beat_indices < length]

    # Place Gaussian impulses at beat positions
    sigma = max(1.0, period_frames / 20.0)  # Width relative to beat period
    for idx in beat_indices:
        # Add Gaussian centered at this beat
        start = max(0, int(idx - 3 * sigma))
        end = min(length, int(idx + 3 * sigma) + 1)
        x = np.arange(start, end)
        pulse[start:end] += np.exp(-0.5 * ((x - idx) / sigma) ** 2)

    return pulse


def _parabolic_interpolation(correlation: np.ndarray, peak_idx: int) -> float:
    """
    Refine peak location using parabolic interpolation for sub-frame precision.

    Fits a parabola to the peak and its neighbors, returns the continuous
    maximum location.
    """
    if peak_idx <= 0 or peak_idx >= len(correlation) - 1:
        return float(peak_idx)

    y0 = correlation[peak_idx - 1]
    y1 = correlation[peak_idx]
    y2 = correlation[peak_idx + 1]

    # Denominator check to avoid division by zero
    denom = y0 - 2 * y1 + y2
    if abs(denom) < 1e-10:
        return float(peak_idx)

    delta = 0.5 * (y0 - y2) / denom
    return peak_idx + delta


def add_common_cli_args(parser: argparse.ArgumentParser) -> None:
    """Add standard CLI arguments shared across all click remover scripts."""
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
        "--start",
        type=float,
        default=0.0,
        help="Start position in seconds for analysis and processing (default: 0)",
    )
    parser.add_argument(
        "--click-offset",
        type=float,
        default=None,
        help="Manual click offset in ms. Defaults to 0 (beat 0 at sample 0) if not provided",
    )
    parser.add_argument(
        "--beep-duration",
        type=float,
        default=80,
        help="Beep duration in ms (default: 80). Too short = incomplete removal. Too long = damages surrounding audio",
    )
    parser.add_argument("--quiet", action="store_true", help="Suppress progress output")


@dataclass
class ProcessingConfig:
    """Configuration for audio processing with offset detection."""

    bpm: float
    duration_seconds: float
    start_seconds: float = 0.0
    click_offset_ms: Optional[float] = None
    beep_duration_ms: float = 80.0
    highpass_freq: float = 1000.0


def compute_beat_grid(
    audio: np.ndarray,
    sample_rate: int,
    config: ProcessingConfig,
    verbose: bool = False,
) -> Tuple[np.ndarray, int, float, str]:
    """
    Compute beat grid with optional manual offset.

    Auto-detection is NOT performed by default. Offset defaults to 0
    unless explicitly provided via config.click_offset_ms.
    """
    start_sample = int(config.start_seconds * sample_rate)
    segment_length = int(config.duration_seconds * sample_rate)
    beat_period_samples = int((60.0 / config.bpm) * sample_rate)
    beat_period_ms = (60.0 / config.bpm) * 1000.0

    if config.click_offset_ms is not None:
        offset_ms = config.click_offset_ms
        offset_source = "manual"
    else:
        offset_ms = 0.0
        offset_source = "default"

    offset_samples = int((offset_ms / 1000.0) * sample_rate)
    beat_positions = offset_samples + np.arange(0, segment_length, beat_period_samples)

    if verbose:
        if config.click_offset_ms is not None:
            print(
                f"  Click offset: {offset_ms:.1f} ms ({offset_source}, period {beat_period_ms:.1f} ms)"
            )
        if config.start_seconds > 0:
            print(
                f"  Start position: {config.start_seconds:.2f}s (sample {start_sample})"
            )

    return beat_positions, start_sample, offset_ms, offset_source


class ClickRemover(ABC):
    """
    Abstract base class for click removal algorithms.

    Subclasses must implement:
        - process_channel(): Process a single audio channel
        - get_params(): Return current parameters
        - set_params(): Update parameters
        - tunable_params(): Return list of tunable parameter names with ranges
    """

    @abstractmethod
    def process_channel(
        self,
        channel: np.ndarray,
        sample_rate: int,
        beat_positions: np.ndarray,
        beep_duration_ms: float,
    ) -> np.ndarray:
        """
        Process a single audio channel to remove clicks.

        Args:
            channel: 1D audio array
            sample_rate: Sample rate in Hz
            beat_positions: Array of beat positions in samples
            beep_duration_ms: Duration of each beep in milliseconds

        Returns:
            Processed audio channel
        """
        pass

    @abstractmethod
    def get_params(self) -> ClickRemoverParams:
        """Return current parameters."""
        pass

    @abstractmethod
    def set_params(self, **kwargs):
        """Update parameters."""
        pass

    @classmethod
    @abstractmethod
    def tunable_params(cls) -> Dict[str, Tuple[float, float, float]]:
        """
        Return tunable parameters with (min, max, default) ranges.

        Example:
            {'ar_order': (32, 512, 128), 'iterations': (1, 20, 5)}
        """
        pass

    @classmethod
    @abstractmethod
    def name(cls) -> str:
        """Return algorithm name for display/CLI."""
        pass

    def process(
        self,
        audio: np.ndarray,
        sample_rate: int,
        beat_positions: np.ndarray,
        beep_duration_ms: float,
        verbose: bool = False,
    ) -> np.ndarray:
        """
        Process audio (mono or stereo) to remove clicks.

        Args:
            audio: Audio array (1D for mono, 2D for stereo)
            sample_rate: Sample rate in Hz
            beat_positions: Array of beat positions in samples
            beep_duration_ms: Duration of each beep in milliseconds
            verbose: Print progress

        Returns:
            Processed audio
        """
        result = audio.copy()

        if audio.ndim == 1:
            if verbose:
                print(f"  Processing mono channel with {self.name()}...")
            result = self.process_channel(
                result, sample_rate, beat_positions, beep_duration_ms
            )
        else:
            num_channels = audio.shape[1]
            for ch in range(num_channels):
                if verbose:
                    print(
                        f"  Processing channel {ch + 1}/{num_channels} with {self.name()}..."
                    )
                result[:, ch] = self.process_channel(
                    result[:, ch], sample_rate, beat_positions, beep_duration_ms
                )

        return result

    def process_file(
        self,
        input_path: str,
        output_path: str,
        bpm: float,
        duration_seconds: float,
        beep_duration_ms: float = 80.0,
        start_seconds: float = 0.0,
        click_offset_ms: Optional[float] = None,
        verbose: bool = True,
    ):
        """
        Process an audio file end-to-end with offset detection.

        Args:
            input_path: Input WAV file
            output_path: Output WAV file
            bpm: Beats per minute
            duration_seconds: Duration to process
            beep_duration_ms: Beep duration in milliseconds
            start_seconds: Start position in seconds
            click_offset_ms: Manual offset override (None = auto-detect)
            verbose: Print progress
        """
        if verbose:
            print(f"Loading audio: {input_path}")

        sample_rate, audio, original_dtype = load_audio(input_path)
        self.set_params(beep_duration_ms=beep_duration_ms)

        if verbose:
            num_channels = 1 if audio.ndim == 1 else audio.shape[1]
            print(f"  Sample rate: {sample_rate} Hz")
            print(f"  Channels: {num_channels}")
            print(f"  Duration: {len(audio) / sample_rate:.2f} seconds")
            print(f"  BPM: {bpm}")
            print(f"  Algorithm: {self.name()}")
            print(f"  Params: {self.get_params()}")

        config = ProcessingConfig(
            bpm=bpm,
            duration_seconds=duration_seconds,
            start_seconds=start_seconds,
            click_offset_ms=click_offset_ms,
            beep_duration_ms=beep_duration_ms,
        )

        beat_positions, start_sample, _, _ = compute_beat_grid(
            audio, sample_rate, config, verbose
        )

        if verbose:
            print(f"  Beats to process: {len(beat_positions)}")

        end_sample = start_sample + int(duration_seconds * sample_rate)
        audio_segment = (
            audio[start_sample:end_sample]
            if audio.ndim == 1
            else audio[start_sample:end_sample, :]
        )

        audio_out = self.process(
            audio_segment, sample_rate, beat_positions, beep_duration_ms, verbose
        )

        result = audio.copy()
        if audio.ndim == 1:
            result[start_sample : start_sample + len(audio_out)] = audio_out
        else:
            result[start_sample : start_sample + len(audio_out), :] = audio_out

        if verbose:
            print(f"Saving output: {output_path}")

        save_audio(output_path, sample_rate, result, original_dtype)

        if verbose:
            print("Done!")
