#!/usr/bin/env python3
"""
Metronome Removal Using Frequency-Targeted Spectral Subtraction

Instead of inpainting the entire gap (which causes wobble artifacts),
this approach only attenuates the specific frequency bands where the 
metronome beep exists, leaving the underlying music intact.
"""

import numpy as np
import scipy.io.wavfile as wav
from scipy.signal import stft, istft
import argparse
from typing import Tuple, List
from dataclasses import dataclass


@dataclass
class SpectralParams:
    n_fft: int = 2048
    hop_length: int = 512
    freq_bandwidth: float = 100.0
    attenuation_db: float = 40.0
    fade_bins: int = 3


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


def create_frequency_mask(
    freqs: np.ndarray,
    target_freq: float,
    bandwidth: float,
    fade_bins: int,
    attenuation_db: float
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


def remove_metronome_spectral(
    channel: np.ndarray,
    sample_rate: int,
    beat_times: List[float],
    is_downbeat: List[bool],
    downbeat_freq: float,
    upbeat_freq: float,
    beep_duration_ms: float,
    params: SpectralParams,
    verbose: bool = True
) -> np.ndarray:
    n = len(channel)
    
    f, t, Zxx = stft(channel, fs=sample_rate, nperseg=params.n_fft, 
                     noverlap=params.n_fft - params.hop_length)
    
    downbeat_mask = create_frequency_mask(
        f, downbeat_freq, params.freq_bandwidth, 
        params.fade_bins, params.attenuation_db
    )
    upbeat_mask = create_frequency_mask(
        f, upbeat_freq, params.freq_bandwidth,
        params.fade_bins, params.attenuation_db
    )
    
    beep_duration_sec = beep_duration_ms / 1000.0
    time_resolution = t[1] - t[0] if len(t) > 1 else params.hop_length / sample_rate
    beep_frames = int(np.ceil(beep_duration_sec / time_resolution))
    
    Zxx_filtered = Zxx.copy()
    total_beats = len(beat_times)
    
    for i, (beat_time, is_down) in enumerate(zip(beat_times, is_downbeat)):
        if verbose and (i % 100 == 0 or i == total_beats - 1):
            print(f"    Processing beat {i + 1}/{total_beats}...")
        
        frame_idx = int(beat_time / time_resolution)
        
        if frame_idx >= len(t):
            continue
        
        mask = downbeat_mask if is_down else upbeat_mask
        
        for j in range(beep_frames + 2):
            target_frame = frame_idx + j
            if target_frame >= Zxx_filtered.shape[1]:
                break
            
            if j == 0:
                envelope = 0.5
            elif j == beep_frames + 1:
                envelope = 0.5
            else:
                envelope = 1.0
            
            effective_mask = 1.0 - envelope * (1.0 - mask)
            Zxx_filtered[:, target_frame] *= effective_mask
    
    _, result = istft(Zxx_filtered, fs=sample_rate, nperseg=params.n_fft,
                      noverlap=params.n_fft - params.hop_length)
    
    if len(result) > n:
        result = result[:n]
    elif len(result) < n:
        result = np.pad(result, (0, n - len(result)))
    
    return result


def process_audio(
    input_path: str,
    output_path: str,
    bpm: float,
    duration_seconds: float,
    downbeat_freq: float,
    upbeat_freq: float,
    beep_duration_ms: float = 80.0,
    time_signature: int = 3,
    bandwidth: float = 100.0,
    attenuation_db: float = 40.0,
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
        print(f"  Downbeat frequency: {downbeat_freq} Hz")
        print(f"  Upbeat frequency: {upbeat_freq} Hz")
        print(f"  Beep duration: {beep_duration_ms} ms")
        print(f"  Bandwidth: {bandwidth} Hz")
        print(f"  Attenuation: {attenuation_db} dB")
    
    params = SpectralParams()
    params.freq_bandwidth = bandwidth
    params.attenuation_db = attenuation_db
    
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
        audio_out = remove_metronome_spectral(
            audio_out, sample_rate, beat_times, is_downbeat,
            downbeat_freq, upbeat_freq, beep_duration_ms, params, verbose
        )
    else:
        for ch in range(num_channels):
            if verbose:
                print(f"  Processing channel {ch + 1}/{num_channels}...")
            audio_out[:, ch] = remove_metronome_spectral(
                audio_out[:, ch], sample_rate, beat_times, is_downbeat,
                downbeat_freq, upbeat_freq, beep_duration_ms, params, verbose
            )
    
    if verbose:
        print(f"Saving output: {output_path}")
    
    save_audio(output_path, sample_rate, audio_out, original_dtype)
    
    if verbose:
        print("Done!")


def main():
    parser = argparse.ArgumentParser(
        description='Remove metronome beeps using frequency-targeted spectral subtraction',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example:
    python remove_metronome_spectral.py input.wav output.wav \\
        --bpm 145 --time-sig 3 \\
        --downbeat-freq 1540 --upbeat-freq 1140 \\
        --beep-duration 80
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
    parser.add_argument('--downbeat-freq', type=float, required=True,
                        help='Downbeat (beat 1) frequency in Hz')
    parser.add_argument('--upbeat-freq', type=float, required=True,
                        help='Upbeat (beats 2, 3, ...) frequency in Hz')
    parser.add_argument('--beep-duration', type=float, default=80,
                        help='Beep duration in milliseconds (default: 80)')
    parser.add_argument('--bandwidth', type=float, default=100,
                        help='Frequency bandwidth to attenuate in Hz (default: 100)')
    parser.add_argument('--attenuation', type=float, default=40,
                        help='Attenuation in dB (default: 40)')
    parser.add_argument('--quiet', action='store_true',
                        help='Suppress progress output')
    
    args = parser.parse_args()
    
    process_audio(
        args.input,
        args.output,
        args.bpm,
        args.duration,
        args.downbeat_freq,
        args.upbeat_freq,
        args.beep_duration,
        args.time_sig,
        args.bandwidth,
        args.attenuation,
        verbose=not args.quiet
    )


if __name__ == '__main__':
    main()
