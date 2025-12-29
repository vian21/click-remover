#!/usr/bin/env python3
"""
Metronome Removal Using Spectral Interpolation

For tonal metronome beeps, surgically removes the beep frequencies at beat positions
using STFT-based interpolation with smooth crossfading to avoid artifacts.
"""

import numpy as np
import scipy.io.wavfile as wav
from scipy.signal import stft, istft
import argparse
from typing import Tuple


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


def freq_to_bin(freq: float, sample_rate: int, n_fft: int) -> int:
    return int(round(freq * n_fft / sample_rate))


def remove_metronome_spectral(channel: np.ndarray, sample_rate: int, beat_positions: np.ndarray,
                               beep_freqs: list, beep_duration_ms: float = 80.0,
                               freq_bandwidth: float = 30.0) -> np.ndarray:
    n_fft = 2048
    hop_length = 512
    
    _, times, Zxx = stft(channel, fs=sample_rate, nperseg=n_fft, noverlap=n_fft - hop_length)
    
    Zxx_modified = Zxx.copy()
    
    beep_duration_samples = int(beep_duration_ms / 1000.0 * sample_rate)
    
    for freq in beep_freqs:
        center_bin = freq_to_bin(freq, sample_rate, n_fft)
        bandwidth_bins = max(1, freq_to_bin(freq_bandwidth, sample_rate, n_fft))
        
        low_bin = max(0, center_bin - bandwidth_bins)
        high_bin = min(Zxx.shape[0] - 1, center_bin + bandwidth_bins)
        
        for beat_pos in beat_positions:
            if beat_pos >= len(channel):
                continue
            
            beat_time = beat_pos / sample_rate
            beep_end_time = (beat_pos + beep_duration_samples) / sample_rate
            
            time_indices = np.where((times >= beat_time - 0.01) & (times <= beep_end_time + 0.01))[0]
            
            if len(time_indices) == 0:
                continue
            
            pre_idx = max(0, time_indices[0] - 2)
            post_idx = min(len(times) - 1, time_indices[-1] + 2)
            
            for bin_idx in range(low_bin, high_bin + 1):
                pre_mag = np.abs(Zxx[bin_idx, pre_idx])
                post_mag = np.abs(Zxx[bin_idx, post_idx])
                pre_phase = np.angle(Zxx[bin_idx, pre_idx])
                post_phase = np.angle(Zxx[bin_idx, post_idx])
                
                for i, t_idx in enumerate(time_indices):
                    alpha = i / max(1, len(time_indices) - 1)
                    
                    interp_mag = pre_mag * (1 - alpha) + post_mag * alpha
                    
                    phase_diff = post_phase - pre_phase
                    if phase_diff > np.pi:
                        phase_diff -= 2 * np.pi
                    elif phase_diff < -np.pi:
                        phase_diff += 2 * np.pi
                    interp_phase = pre_phase + alpha * phase_diff
                    
                    Zxx_modified[bin_idx, t_idx] = interp_mag * np.exp(1j * interp_phase)
    
    _, reconstructed = istft(Zxx_modified, fs=sample_rate, nperseg=n_fft, noverlap=n_fft - hop_length)
    
    min_len = min(len(channel), len(reconstructed))
    result = channel.copy()
    result[:min_len] = reconstructed[:min_len]
    
    return result


def process_audio(input_path: str, output_path: str, bpm: float, 
                  duration_seconds: float, beep_duration_ms: float = 80.0,
                  downbeat_freq: float = 1547.0, upbeat_freq: float = 1135.0,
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
        print(f"  Target frequencies: {downbeat_freq}Hz (downbeat), {upbeat_freq}Hz (upbeat)")
    
    beat_positions = get_beat_sample_positions(sample_rate, bpm, duration_seconds)
    
    if verbose:
        print(f"  Beats to process: {len(beat_positions)}")
    
    beep_freqs = [downbeat_freq, upbeat_freq]
    
    audio_out = audio.copy()
    
    if audio.ndim == 1:
        if verbose:
            print("  Processing mono channel...")
        audio_out = remove_metronome_spectral(audio_out, sample_rate, beat_positions,
                                               beep_freqs, beep_duration_ms)
    else:
        for ch in range(num_channels):
            if verbose:
                print(f"  Processing channel {ch + 1}/{num_channels}...")
            audio_out[:, ch] = remove_metronome_spectral(audio_out[:, ch], sample_rate, 
                                                          beat_positions, beep_freqs, 
                                                          beep_duration_ms)
    
    if verbose:
        print(f"Saving output: {output_path}")
    
    save_audio(output_path, sample_rate, audio_out, original_dtype)
    
    if verbose:
        print("Done!")


def main():
    parser = argparse.ArgumentParser(
        description='Remove metronome beeps using spectral interpolation'
    )
    parser.add_argument('input', help='Input WAV file')
    parser.add_argument('output', help='Output WAV file')
    parser.add_argument('--bpm', type=float, default=145,
                        help='Beats per minute (default: 145)')
    parser.add_argument('--duration', type=float, default=570,
                        help='Duration to process in seconds (default: 570 = 9:30)')
    parser.add_argument('--beep-duration', type=float, default=80,
                        help='Beep duration in milliseconds (default: 80)')
    parser.add_argument('--downbeat-freq', type=float, default=1547.0,
                        help='Downbeat beep frequency in Hz (default: 1547)')
    parser.add_argument('--upbeat-freq', type=float, default=1135.0,
                        help='Upbeat beep frequency in Hz (default: 1135)')
    parser.add_argument('--quiet', action='store_true',
                        help='Suppress progress output')
    
    args = parser.parse_args()
    
    process_audio(
        args.input,
        args.output,
        args.bpm,
        args.duration,
        args.beep_duration,
        args.downbeat_freq,
        args.upbeat_freq,
        verbose=not args.quiet
    )


if __name__ == '__main__':
    main()
