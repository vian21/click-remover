#!/usr/bin/env python3
"""
Metronome Removal Using Linear Prediction Coefficient (LPC) Method

Based on "Audio Click Removal Using Linear Prediction" by Knapp & Bashir.
Removes periodic metronome beeps by replacing corrupted samples using LPC prediction.
"""

import numpy as np
import scipy.io.wavfile as wav
from scipy.signal import lfilter
from scipy.linalg import solve_toeplitz
import argparse
from typing import Tuple
import sys


def compute_lpc(signal: np.ndarray, order: int) -> np.ndarray:
    """Compute LPC coefficients using autocorrelation method (Levinson-Durbin)."""
    n = len(signal)
    if n <= order:
        raise ValueError("Signal too short for LPC order")
    
    r = np.correlate(signal, signal, mode='full')
    r = r[n - 1:]
    
    r_col = r[:order]
    r_row = r[:order]
    a = solve_toeplitz((r_col, r_row), -r[1:order + 1])
    
    return np.concatenate([[1.0], a])


def load_audio(filepath: str) -> Tuple[int, np.ndarray, np.dtype]:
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


def save_audio(filepath: str, sample_rate: int, audio: np.ndarray, original_dtype: np.dtype):
    audio = np.clip(audio, -1.0, 1.0)
    
    if original_dtype == np.int16:
        audio = (audio * 32767).astype(np.int16)
    elif original_dtype == np.int32:
        audio = (audio * 2147483647).astype(np.int32)
    elif original_dtype == np.uint8:
        audio = ((audio + 1) * 127.5).astype(np.uint8)
    
    wav.write(filepath, sample_rate, audio)


def get_beat_positions(sample_rate: int, bpm: float, duration_seconds: float) -> np.ndarray:
    beat_period_samples = int((60.0 / bpm) * sample_rate)
    total_samples = int(duration_seconds * sample_rate)
    return np.arange(0, total_samples, beat_period_samples)


def remove_beep_lpc(audio_channel: np.ndarray, beat_pos: int, 
                    beep_duration_samples: int, lpc_order: int = 256,
                    pre_window: int = 2000, post_extension: int = 1024) -> np.ndarray:
    beep_start = max(0, beat_pos - int(beep_duration_samples * 0.1))
    beep_end = beep_start + beep_duration_samples
    
    window_start = max(0, beep_start - pre_window)
    window_end = min(len(audio_channel), beep_end + post_extension)
    
    if window_end - window_start < lpc_order + beep_duration_samples:
        return audio_channel
    
    if window_start < lpc_order:
        return audio_channel
    
    window = audio_channel[window_start:window_end].copy()
    
    rel_beep_start = beep_start - window_start
    rel_beep_end = beep_end - window_start
    
    clean_samples = window[:rel_beep_start]
    if len(clean_samples) < lpc_order + 1:
        return audio_channel
    
    try:
        lpc_coeffs = compute_lpc(clean_samples, lpc_order)
    except Exception:
        return audio_channel
    
    whitened = lfilter(lpc_coeffs, [1.0], window)
    
    replacement_length = rel_beep_end - rel_beep_start + post_extension
    
    source_start = lpc_order
    source_end = source_start + replacement_length
    
    if source_end > rel_beep_start:
        replacement_length = rel_beep_start - source_start
        if replacement_length <= 0:
            return audio_channel
    
    replacement_region = whitened[source_start:source_start + replacement_length]
    
    dest_start = rel_beep_start + lpc_order
    dest_end = dest_start + replacement_length
    
    if dest_end <= len(whitened):
        whitened[dest_start:dest_end] = replacement_region
    
    restored = lfilter([1.0], lpc_coeffs, whitened)
    
    copy_start = lpc_order
    copy_end = len(window) - lpc_order
    
    if copy_end > copy_start:
        audio_channel[window_start + copy_start:window_start + copy_end] = \
            restored[copy_start:copy_end]
    
    return audio_channel


def process_audio(input_path: str, output_path: str, bpm: float, 
                  duration_seconds: float, beep_duration_ms: float = 80.0, 
                  verbose: bool = True):
    if verbose:
        print(f"Loading audio: {input_path}")
    
    sample_rate, audio, original_dtype = load_audio(input_path)
    
    num_channels = 1
    if audio.ndim == 2:
        num_channels = audio.shape[1]
    
    if verbose:
        print(f"  Sample rate: {sample_rate} Hz")
        print(f"  Channels: {num_channels}")
        print(f"  Duration: {len(audio) / sample_rate:.2f} seconds")
        print(f"  BPM: {bpm}")
    
    beat_positions = get_beat_positions(sample_rate, bpm, duration_seconds)
    
    if verbose:
        print(f"  Beats to process: {len(beat_positions)}")
    
    beep_duration_samples = int(beep_duration_ms / 1000.0 * sample_rate)
    
    if verbose:
        print(f"  Beep duration: {beep_duration_ms}ms ({beep_duration_samples} samples)")
    
    lpc_order = 512
    pre_window = 4000
    post_extension = 2048
    
    audio_out = audio.copy()
    
    if audio.ndim == 1:
        for i, beat_pos in enumerate(beat_positions):
            if beat_pos >= len(audio_out):
                break
            audio_out = remove_beep_lpc(audio_out, beat_pos, beep_duration_samples,
                                        lpc_order, pre_window, post_extension)
            if verbose and (i + 1) % 100 == 0:
                print(f"  Processed {i + 1}/{len(beat_positions)} beats...")
    else:
        for ch in range(num_channels):
            if verbose:
                print(f"  Processing channel {ch + 1}/{num_channels}...")
            
            channel = audio_out[:, ch].copy()
            for i, beat_pos in enumerate(beat_positions):
                if beat_pos >= len(channel):
                    break
                channel = remove_beep_lpc(channel, beat_pos, beep_duration_samples,
                                          lpc_order, pre_window, post_extension)
                if verbose and (i + 1) % 200 == 0:
                    print(f"    Processed {i + 1}/{len(beat_positions)} beats...")
            
            audio_out[:, ch] = channel
    
    if verbose:
        print(f"Saving output: {output_path}")
    
    save_audio(output_path, sample_rate, audio_out, original_dtype)
    
    if verbose:
        print("Done!")


def main():
    parser = argparse.ArgumentParser(
        description='Remove metronome beeps from audio using LPC method'
    )
    parser.add_argument('input', help='Input WAV file')
    parser.add_argument('output', help='Output WAV file')
    parser.add_argument('--bpm', type=float, default=145,
                        help='Beats per minute (default: 145)')
    parser.add_argument('--duration', type=float, default=570,
                        help='Duration to process in seconds (default: 570 = 9:30)')
    parser.add_argument('--beep-duration', type=float, default=80,
                        help='Beep duration in milliseconds (default: 80)')
    parser.add_argument('--quiet', action='store_true',
                        help='Suppress progress output')
    
    args = parser.parse_args()
    
    process_audio(
        args.input,
        args.output,
        args.bpm,
        args.duration,
        args.beep_duration,
        verbose=not args.quiet
    )


if __name__ == '__main__':
    main()
