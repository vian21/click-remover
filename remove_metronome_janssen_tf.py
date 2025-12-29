#!/usr/bin/env python3
"""
Metronome Removal Using Janssen-TF Algorithm (Optimized)

Implements a simplified/optimized version of the Janssen 2.0 algorithm for audio 
inpainting in the time-frequency domain.

Based on: "Janssen 2.0: Audio Inpainting in the Time-frequency Domain" 
          by Mokrý, Balušík, Rajmic (EUSIPCO 2025)
"""

import numpy as np
import scipy.io.wavfile as wav
from scipy.signal import stft, istft
from scipy.linalg import solve_toeplitz
import argparse
from typing import Tuple, Optional
from dataclasses import dataclass


@dataclass
class JanssenTFParams:
    ar_order: int = 128
    outer_iterations: int = 5
    n_fft: int = 1024
    hop_length: int = 256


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


def get_beat_sample_positions(sample_rate: int, bpm: float, duration_seconds: float) -> np.ndarray:
    beat_period_samples = int((60.0 / bpm) * sample_rate)
    total_samples = int(duration_seconds * sample_rate)
    return np.arange(0, total_samples, beat_period_samples)


def lpc_coefficients_fast(signal: np.ndarray, order: int) -> np.ndarray:
    """Fast LPC using numpy's correlate and scipy's solve_toeplitz."""
    n = len(signal)
    if n < order + 1:
        return np.array([1.0] + [0.0] * order)
    
    # Autocorrelation via FFT
    fft_size = 1 << (2 * n - 1).bit_length()
    X = np.fft.rfft(signal, fft_size)
    r = np.fft.irfft(X * np.conj(X), fft_size)[:order + 1].real / n
    
    if r[0] <= 1e-10:
        return np.array([1.0] + [0.0] * order)
    
    # Solve Toeplitz system: R @ a = -r[1:]
    try:
        a_coeffs = solve_toeplitz(r[:order], -r[1:order + 1])
        return np.concatenate([[1.0], a_coeffs])
    except Exception:
        return np.array([1.0] + [0.0] * order)


def ar_extrapolate_forward(signal: np.ndarray, ar_coef: np.ndarray, n_predict: int) -> np.ndarray:
    """Extrapolate signal forward using AR model."""
    p = len(ar_coef) - 1
    result = np.zeros(n_predict)
    
    # Use last p samples as initial conditions
    history = signal[-p:].copy() if len(signal) >= p else np.pad(signal, (p - len(signal), 0))
    
    for i in range(n_predict):
        # AR prediction: x[n] = -sum(a[k] * x[n-k]) for k=1..p
        pred = -np.dot(ar_coef[1:], history[::-1])
        result[i] = pred
        history = np.roll(history, -1)
        history[-1] = pred
    
    return result


def ar_extrapolate_backward(signal: np.ndarray, ar_coef: np.ndarray, n_predict: int) -> np.ndarray:
    """Extrapolate signal backward using AR model."""
    return ar_extrapolate_forward(signal[::-1], ar_coef, n_predict)[::-1]


def janssen_inpaint_gap(signal: np.ndarray, gap_start: int, gap_end: int,
                        params: JanssenTFParams) -> np.ndarray:
    """
    Inpaint a single gap using simplified Janssen-TF approach.
    
    Uses AR prediction from both sides and blends with STFT consistency.
    """
    n = len(signal)
    gap_len = gap_end - gap_start
    
    if gap_len <= 0:
        return signal
    
    result = signal.copy()
    
    # Get context before and after gap
    ctx_before = signal[max(0, gap_start - params.ar_order * 2):gap_start]
    ctx_after = signal[gap_end:min(n, gap_end + params.ar_order * 2)]
    
    if len(ctx_before) < params.ar_order // 2 or len(ctx_after) < params.ar_order // 2:
        # Not enough context, use simple interpolation
        result[gap_start:gap_end] = np.linspace(
            signal[max(0, gap_start - 1)],
            signal[min(n - 1, gap_end)],
            gap_len
        )
        return result
    
    # Estimate AR model from context (combined before and after)
    context = np.concatenate([ctx_before, ctx_after])
    ar_coef = lpc_coefficients_fast(context, params.ar_order)
    
    # Forward prediction from before gap
    pred_forward = ar_extrapolate_forward(ctx_before, ar_coef, gap_len)
    
    # Backward prediction from after gap  
    pred_backward = ar_extrapolate_backward(ctx_after, ar_coef, gap_len)
    
    # Blend forward and backward predictions with crossfade
    blend = np.linspace(0, 1, gap_len)
    blended = pred_forward * (1 - blend) + pred_backward * blend
    
    # Iterative refinement with STFT consistency
    region_start = max(0, gap_start - params.n_fft)
    region_end = min(n, gap_end + params.n_fft)
    
    for iteration in range(params.outer_iterations):
        # Place current estimate in signal
        result[gap_start:gap_end] = blended
        
        # Extract region for STFT
        region = result[region_start:region_end].copy()
        
        # STFT -> modify -> ISTFT for consistency
        _, _, Zxx = stft(region, nperseg=params.n_fft, noverlap=params.n_fft - params.hop_length)
        
        # Light smoothing in frequency domain (reduce harsh transitions)
        # Apply mild temporal smoothing to magnitude
        mag = np.abs(Zxx)
        phase = np.angle(Zxx)
        
        # Simple 3-point moving average on magnitude along time axis
        if mag.shape[1] >= 3:
            mag_smooth = mag.copy()
            mag_smooth[:, 1:-1] = (mag[:, :-2] + mag[:, 1:-1] + mag[:, 2:]) / 3
            Zxx_smooth = mag_smooth * np.exp(1j * phase)
        else:
            Zxx_smooth = Zxx
        
        # Reconstruct
        _, region_new = istft(Zxx_smooth, nperseg=params.n_fft, noverlap=params.n_fft - params.hop_length)
        
        # Extract gap portion
        gap_in_region_start = gap_start - region_start
        gap_in_region_end = gap_end - region_start
        
        if gap_in_region_end <= len(region_new) and gap_in_region_start >= 0:
            reconstructed_gap = region_new[gap_in_region_start:gap_in_region_end]
            
            if len(reconstructed_gap) == gap_len:
                # Blend with AR prediction (AR for structure, STFT for smoothness)
                alpha = 0.3  # Weight for STFT reconstruction
                blended = (1 - alpha) * blended + alpha * reconstructed_gap
        
        # Re-estimate AR from updated solution for next iteration
        if iteration < params.outer_iterations - 1:
            updated_ctx = np.concatenate([
                result[max(0, gap_start - params.ar_order):gap_start],
                blended,
                result[gap_end:min(n, gap_end + params.ar_order)]
            ])
            if len(updated_ctx) > params.ar_order * 2:
                ar_coef = lpc_coefficients_fast(updated_ctx, params.ar_order)
    
    result[gap_start:gap_end] = blended
    
    # Apply smooth crossfade at boundaries
    fade_len = min(32, gap_len // 4, gap_start, n - gap_end)
    if fade_len > 1:
        fade_in = np.linspace(0, 1, fade_len)
        fade_out = np.linspace(1, 0, fade_len)
        
        # Blend at start of gap
        result[gap_start:gap_start + fade_len] = (
            signal[gap_start:gap_start + fade_len] * fade_out +
            result[gap_start:gap_start + fade_len] * fade_in
        )
        
        # Blend at end of gap
        result[gap_end - fade_len:gap_end] = (
            result[gap_end - fade_len:gap_end] * fade_out +
            signal[gap_end - fade_len:gap_end] * fade_in
        )
    
    return result


def remove_metronome_janssen_tf(channel: np.ndarray, sample_rate: int, 
                                 beat_positions: np.ndarray,
                                 beep_duration_ms: float = 80.0,
                                 params: Optional[JanssenTFParams] = None,
                                 verbose: bool = True) -> np.ndarray:
    if params is None:
        params = JanssenTFParams()
        # Scale AR order to sample rate (keep it reasonable)
        params.ar_order = min(256, int(0.01 * sample_rate))  # ~10ms worth
    
    n = len(channel)
    beep_duration_samples = int(beep_duration_ms / 1000.0 * sample_rate)
    
    result = channel.copy()
    total_beats = len(beat_positions)
    
    for i, beat_pos in enumerate(beat_positions):
        if beat_pos >= n:
            continue
        
        if verbose and (i % 100 == 0 or i == total_beats - 1):
            print(f"    Processing beat {i + 1}/{total_beats}...")
        
        gap_start = int(beat_pos)
        gap_end = min(int(beat_pos + beep_duration_samples), n)
        
        result = janssen_inpaint_gap(result, gap_start, gap_end, params)
    
    return result


def process_audio(input_path: str, output_path: str, bpm: float,
                  duration_seconds: float, beep_duration_ms: float = 80.0,
                  outer_iterations: int = 5, verbose: bool = True):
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
        print(f"  Beep duration: {beep_duration_ms}ms")
        print(f"  Outer iterations: {outer_iterations}")
    
    params = JanssenTFParams()
    params.ar_order = min(256, int(0.01 * sample_rate))
    params.outer_iterations = outer_iterations
    params.n_fft = 1024
    params.hop_length = 256
    
    if verbose:
        print(f"  AR order: {params.ar_order}")
    
    beat_positions = get_beat_sample_positions(sample_rate, bpm, duration_seconds)
    
    if verbose:
        print(f"  Beats to process: {len(beat_positions)}")
    
    audio_out = audio.copy()
    
    if audio.ndim == 1:
        if verbose:
            print("  Processing mono channel...")
        audio_out = remove_metronome_janssen_tf(
            audio_out, sample_rate, beat_positions,
            beep_duration_ms, params, verbose
        )
    else:
        for ch in range(num_channels):
            if verbose:
                print(f"  Processing channel {ch + 1}/{num_channels}...")
            audio_out[:, ch] = remove_metronome_janssen_tf(
                audio_out[:, ch], sample_rate, beat_positions,
                beep_duration_ms, params, verbose
            )
    
    if verbose:
        print(f"Saving output: {output_path}")
    
    save_audio(output_path, sample_rate, audio_out, original_dtype)
    
    if verbose:
        print("Done!")


def main():
    parser = argparse.ArgumentParser(
        description='Remove metronome beeps using Janssen-TF algorithm',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example:
    python remove_metronome_janssen_tf.py input.wav output.wav --bpm 145

Based on: "Janssen 2.0: Audio Inpainting in the Time-frequency Domain"
          by Mokrý, Balušík, Rajmic (EUSIPCO 2025)
        """
    )
    parser.add_argument('input', help='Input WAV file')
    parser.add_argument('output', help='Output WAV file')
    parser.add_argument('--bpm', type=float, default=145,
                        help='Beats per minute (default: 145)')
    parser.add_argument('--duration', type=float, default=60,
                        help='Duration to process in seconds (default: 60)')
    parser.add_argument('--beep-duration', type=float, default=80,
                        help='Beep duration in milliseconds (default: 80)')
    parser.add_argument('--iterations', type=int, default=5,
                        help='Refinement iterations per gap (default: 5)')
    parser.add_argument('--quiet', action='store_true',
                        help='Suppress progress output')
    
    args = parser.parse_args()
    
    process_audio(
        args.input,
        args.output,
        args.bpm,
        args.duration,
        args.beep_duration,
        args.iterations,
        verbose=not args.quiet
    )


if __name__ == '__main__':
    main()
