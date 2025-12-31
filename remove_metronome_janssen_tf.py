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
from typing import Tuple, Optional, List
from dataclasses import dataclass


@dataclass
class JanssenTFParams:
    ar_order: int = 128
    outer_iterations: int = 5
    n_fft: int = 1024
    hop_length: int = 256
    freq_bandwidth: float = 100.0
    attenuation_db: float = 30.0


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


def get_beat_times(bpm: float, duration_seconds: float, time_signature: int = 3) -> Tuple[List[float], List[bool]]:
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


def lpc_coefficients_fast(signal: np.ndarray, order: int) -> np.ndarray:
    n = len(signal)
    if n < order + 1:
        return np.array([1.0] + [0.0] * order)
    
    fft_size = 1 << (2 * n - 1).bit_length()
    X = np.fft.rfft(signal, fft_size)
    r = np.fft.irfft(X * np.conj(X), fft_size)[:order + 1].real / n
    
    if r[0] <= 1e-10:
        return np.array([1.0] + [0.0] * order)
    
    try:
        a_coeffs = solve_toeplitz(r[:order], -r[1:order + 1])
        return np.concatenate([[1.0], a_coeffs])
    except Exception:
        return np.array([1.0] + [0.0] * order)


def ar_extrapolate_forward(signal: np.ndarray, ar_coef: np.ndarray, n_predict: int) -> np.ndarray:
    p = len(ar_coef) - 1
    result = np.zeros(n_predict)
    
    history = signal[-p:].copy() if len(signal) >= p else np.pad(signal, (p - len(signal), 0))
    
    for i in range(n_predict):
        pred = -np.dot(ar_coef[1:], history[::-1])
        result[i] = pred
        history = np.roll(history, -1)
        history[-1] = pred
    
    return result


def ar_extrapolate_backward(signal: np.ndarray, ar_coef: np.ndarray, n_predict: int) -> np.ndarray:
    return ar_extrapolate_forward(signal[::-1], ar_coef, n_predict)[::-1]


def create_frequency_mask(
    freqs: np.ndarray,
    target_freq: float,
    bandwidth: float,
    attenuation_db: float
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
    n_fft: int = 1024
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
    
    _, filtered_region = istft(Zxx, fs=sample_rate, nperseg=n_fft, noverlap=n_fft - hop_length)
    
    if len(filtered_region) >= region_end - region_start:
        result[region_start:region_end] = filtered_region[:region_end - region_start]
    
    return result


def janssen_inpaint_gap(
    signal: np.ndarray,
    gap_start: int,
    gap_end: int,
    params: JanssenTFParams,
    sample_rate: int = 48000,
    target_freq: float = 0.0
) -> np.ndarray:
    n = len(signal)
    gap_len = gap_end - gap_start
    
    if gap_len <= 0:
        return signal
    
    result = signal.copy()
    
    if target_freq > 0:
        result = attenuate_frequency_band(
            result, sample_rate, gap_start, gap_end,
            target_freq, params.freq_bandwidth, params.attenuation_db, params.n_fft
        )
    
    ctx_before = result[max(0, gap_start - params.ar_order * 2):gap_start]
    ctx_after = result[gap_end:min(n, gap_end + params.ar_order * 2)]
    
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
        
        _, _, Zxx = stft(region, nperseg=params.n_fft, noverlap=params.n_fft - params.hop_length)
        
        mag = np.abs(Zxx)
        phase = np.angle(Zxx)
        
        if mag.shape[1] >= 3:
            mag_smooth = mag.copy()
            mag_smooth[:, 1:-1] = (mag[:, :-2] + mag[:, 1:-1] + mag[:, 2:]) / 3
            Zxx_smooth = mag_smooth * np.exp(1j * phase)
        else:
            Zxx_smooth = Zxx
        
        _, region_new = istft(Zxx_smooth, nperseg=params.n_fft, noverlap=params.n_fft - params.hop_length)
        
        gap_in_region_start = gap_start - region_start
        gap_in_region_end = gap_end - region_start
        
        if gap_in_region_end <= len(region_new) and gap_in_region_start >= 0:
            reconstructed_gap = region_new[gap_in_region_start:gap_in_region_end]
            
            if len(reconstructed_gap) == gap_len:
                alpha = 0.3
                blended = (1 - alpha) * blended + alpha * reconstructed_gap
        
        if iteration < params.outer_iterations - 1:
            updated_ctx = np.concatenate([
                result[max(0, gap_start - params.ar_order):gap_start],
                blended,
                result[gap_end:min(n, gap_end + params.ar_order)]
            ])
            if len(updated_ctx) > params.ar_order * 2:
                ar_coef = lpc_coefficients_fast(updated_ctx, params.ar_order)
    
    result[gap_start:gap_end] = blended
    
    fade_len = min(32, gap_len // 4, gap_start, n - gap_end)
    if fade_len > 1:
        fade_in = np.linspace(0, 1, fade_len)
        fade_out = np.linspace(1, 0, fade_len)
        
        result[gap_start:gap_start + fade_len] = (
            signal[gap_start:gap_start + fade_len] * fade_out +
            result[gap_start:gap_start + fade_len] * fade_in
        )
        
        result[gap_end - fade_len:gap_end] = (
            result[gap_end - fade_len:gap_end] * fade_out +
            signal[gap_end - fade_len:gap_end] * fade_in
        )
    
    return result


def remove_metronome_janssen_tf(
    channel: np.ndarray,
    sample_rate: int,
    beat_times: List[float],
    is_downbeat: List[bool],
    beep_duration_ms: float,
    downbeat_freq: float,
    upbeat_freq: float,
    params: JanssenTFParams,
    verbose: bool = True
) -> np.ndarray:
    n = len(channel)
    beep_duration_samples = int(beep_duration_ms / 1000.0 * sample_rate)
    
    result = channel.copy()
    total_beats = len(beat_times)
    
    for i, (beat_time, is_down) in enumerate(zip(beat_times, is_downbeat)):
        if verbose and (i % 100 == 0 or i == total_beats - 1):
            print(f"    Processing beat {i + 1}/{total_beats}...")
        
        gap_start = int(beat_time * sample_rate)
        gap_end = min(gap_start + beep_duration_samples, n)
        
        if gap_start >= n:
            continue
        
        target_freq = downbeat_freq if is_down else upbeat_freq
        
        result = janssen_inpaint_gap(result, gap_start, gap_end, params, sample_rate, target_freq)
    
    return result


def process_audio(
    input_path: str,
    output_path: str,
    bpm: float,
    duration_seconds: float,
    beep_duration_ms: float = 80.0,
    time_signature: int = 3,
    downbeat_freq: float = 0.0,
    upbeat_freq: float = 0.0,
    bandwidth: float = 100.0,
    attenuation_db: float = 30.0,
    outer_iterations: int = 5,
    verbose: bool = True
):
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
        print(f"  Time signature: {time_signature}/4")
        print(f"  Beep duration: {beep_duration_ms}ms")
        print(f"  Outer iterations: {outer_iterations}")
        if downbeat_freq > 0 or upbeat_freq > 0:
            print(f"  Downbeat frequency: {downbeat_freq} Hz")
            print(f"  Upbeat frequency: {upbeat_freq} Hz")
            print(f"  Frequency bandwidth: {bandwidth} Hz")
            print(f"  Attenuation: {attenuation_db} dB")
    
    params = JanssenTFParams()
    params.ar_order = min(256, int(0.01 * sample_rate))
    params.outer_iterations = outer_iterations
    params.n_fft = 1024
    params.hop_length = 256
    params.freq_bandwidth = bandwidth
    params.attenuation_db = attenuation_db
    
    if verbose:
        print(f"  AR order: {params.ar_order}")
    
    beat_times, is_downbeat = get_beat_times(bpm, duration_seconds, time_signature)
    
    if verbose:
        print(f"  Beats to process: {len(beat_times)}")
        n_downbeats = sum(is_downbeat)
        print(f"    Downbeats: {n_downbeats}")
        print(f"    Upbeats: {len(beat_times) - n_downbeats}")
    
    audio_out = audio.copy()
    
    if audio.ndim == 1:
        if verbose:
            print("  Processing mono channel...")
        audio_out = remove_metronome_janssen_tf(
            audio_out, sample_rate, beat_times, is_downbeat,
            beep_duration_ms, downbeat_freq, upbeat_freq, params, verbose
        )
    else:
        for ch in range(num_channels):
            if verbose:
                print(f"  Processing channel {ch + 1}/{num_channels}...")
            audio_out[:, ch] = remove_metronome_janssen_tf(
                audio_out[:, ch], sample_rate, beat_times, is_downbeat,
                beep_duration_ms, downbeat_freq, upbeat_freq, params, verbose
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
    python remove_metronome_janssen_tf.py input.wav output.wav \\
        --bpm 145 --time-sig 3 \\
        --downbeat-freq 1540 --upbeat-freq 1140 \\
        --beep-duration 80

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
    parser.add_argument('--time-sig', type=int, default=3,
                        help='Time signature numerator (default: 3 for 3/4)')
    parser.add_argument('--downbeat-freq', type=float, default=0,
                        help='Downbeat (beat 1) frequency in Hz (0 = no freq targeting)')
    parser.add_argument('--upbeat-freq', type=float, default=0,
                        help='Upbeat (beats 2, 3, ...) frequency in Hz (0 = no freq targeting)')
    parser.add_argument('--beep-duration', type=float, default=80,
                        help='Beep duration in milliseconds (default: 80)')
    parser.add_argument('--bandwidth', type=float, default=100,
                        help='Frequency bandwidth to attenuate in Hz (default: 100)')
    parser.add_argument('--attenuation', type=float, default=30,
                        help='Frequency attenuation in dB (default: 30)')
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
        args.time_sig,
        args.downbeat_freq,
        args.upbeat_freq,
        args.bandwidth,
        args.attenuation,
        args.iterations,
        verbose=not args.quiet
    )


if __name__ == '__main__':
    main()
