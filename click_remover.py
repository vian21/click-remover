#!/usr/bin/env python3
"""
Click Remover Base Class and Utilities

Abstract base class for audio click/metronome removal algorithms.
Provides common audio I/O, beat position calculation, and processing interface.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Tuple, List, Dict, Any, Optional
import numpy as np
import scipy.io.wavfile as wav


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
    sample_rate: int, bpm: float, duration_seconds: float
) -> np.ndarray:
    """Calculate beat positions in samples."""
    beat_period_samples = int((60.0 / bpm) * sample_rate)
    total_samples = int(duration_seconds * sample_rate)
    return np.arange(0, total_samples, beat_period_samples)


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
        verbose: bool = True,
    ):
        """
        Process an audio file end-to-end.

        Args:
            input_path: Input WAV file
            output_path: Output WAV file
            bpm: Beats per minute
            duration_seconds: Duration to process
            beep_duration_ms: Beep duration in milliseconds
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

        beat_positions = get_beat_positions(sample_rate, bpm, duration_seconds)

        if verbose:
            print(f"  Beats to process: {len(beat_positions)}")

        audio_out = self.process(
            audio, sample_rate, beat_positions, beep_duration_ms, verbose
        )

        if verbose:
            print(f"Saving output: {output_path}")

        save_audio(output_path, sample_rate, audio_out, original_dtype)

        if verbose:
            print("Done!")
