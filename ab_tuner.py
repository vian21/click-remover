#!/usr/bin/env python3
"""
A/B Parameter Tuner for Click Removal Algorithms

Ternary search through parameter space using human listening tests.
Each round compares two values that divide the range into thirds,
eliminating one third based on your preference. Converges in O(log₁.₅(n)) rounds.

Supports both LPC and Janssen-TF algorithms.

Controls:
  ← → : Switch between Sample A and Sample B (stops playback)
  Space: Play/Pause current sample
  Enter: Select current sample as winner
  q    : Quit

Usage:
  python ab_tuner.py Ian.wav --bpm 145 --duration 60
  python ab_tuner.py Ian.wav --param beep_duration_ms --range 60 200
  python ab_tuner.py Ian.wav --algo janssen --param ar_order --range 64 256 --beep 287
  python ab_tuner.py Ian.wav --shootout --beep 287  # LPC vs Janssen head-to-head
"""

import numpy as np
import scipy.io.wavfile as wav
from scipy.signal import stft, istft
from scipy.linalg import solve_toeplitz
from scipy.signal import lfilter
import argparse
import os
import sys
import json
import time
import threading
from dataclasses import dataclass, field, asdict
from typing import List, Tuple, Optional, Dict, Any
from datetime import datetime

# Audio playback
try:
    import sounddevice as sd
    HAS_SOUNDDEVICE = True
except ImportError:
    HAS_SOUNDDEVICE = False

# Terminal input handling
try:
    import termios
    import tty
    HAS_TERMIOS = True
except ImportError:
    HAS_TERMIOS = False


# ============================================================================
# NAMING CONVENTION (stored in samples/NAMING.txt)
# ============================================================================

NAMING_CONVENTION = """
# Sample Naming Convention
# ========================
# 
# Format: {source}_{algorithm}_{param1}-{value1}_{param2}-{value2}_{timestamp}.wav
#
# Examples:
#   ian_lpc_beep-80_order-256_20251230-143022.wav
#   ian_janssen_beep-100_iter-5_ar-128_20251230-143055.wav
#
# Parameters:
#   - beep: beep_duration_ms
#   - order: lpc_order (LPC algorithm)
#   - ar: ar_order (Janssen algorithm)
#   - iter: outer_iterations (Janssen algorithm)
#   - nfft: n_fft (Janssen algorithm)
#   - hop: hop_length (Janssen algorithm)
#   - pre: pre_window (LPC algorithm)
#   - post: post_extension (LPC algorithm)
#
# The timestamp ensures uniqueness and allows chronological sorting.
"""


# ============================================================================
# ALGORITHM IMPLEMENTATIONS (copied from existing scripts to be self-contained)
# ============================================================================

@dataclass
class JanssenTFParams:
    ar_order: int = 128
    outer_iterations: int = 5
    n_fft: int = 1024
    hop_length: int = 256


@dataclass 
class LPCParams:
    lpc_order: int = 512
    pre_window: int = 4000
    post_extension: int = 2048


@dataclass
class TuningSession:
    """Tracks a tuning session for reproducibility."""
    source_file: str
    bpm: float
    duration: float
    parameter: str
    algorithm: str
    history: List[Dict[str, Any]] = field(default_factory=list)
    winner: Optional[Dict[str, Any]] = None
    started_at: str = field(default_factory=lambda: datetime.now().isoformat())
    
    def add_round(self, value_a: float, value_b: float, winner_value: float):
        self.history.append({
            "round": len(self.history) + 1,
            "value_a": value_a,
            "value_b": value_b,
            "winner": winner_value
        })
    
    def save(self, path: str):
        with open(path, 'w') as f:
            json.dump(asdict(self), f, indent=2)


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


# --- LPC Algorithm ---

def compute_lpc(signal: np.ndarray, order: int) -> np.ndarray:
    n = len(signal)
    if n <= order:
        return np.array([1.0] + [0.0] * order)
    
    r = np.correlate(signal, signal, mode='full')
    r = r[n - 1:]
    
    r_col = r[:order]
    r_row = r[:order]
    try:
        a = solve_toeplitz((r_col, r_row), -r[1:order + 1])
        return np.concatenate([[1.0], a])
    except Exception:
        return np.array([1.0] + [0.0] * order)


def remove_beep_lpc(audio_channel: np.ndarray, beat_pos: int, 
                    beep_duration_samples: int, params: LPCParams) -> np.ndarray:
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
    
    whitened_result = lfilter(lpc_coeffs, [1.0], window)
    whitened = np.asarray(whitened_result).flatten()
    
    replacement_length = rel_beep_end - rel_beep_start + params.post_extension
    
    source_start = params.lpc_order
    source_end = source_start + replacement_length
    
    if source_end > rel_beep_start:
        replacement_length = rel_beep_start - source_start
        if replacement_length <= 0:
            return audio_channel
    
    replacement_region = whitened[source_start:source_start + replacement_length]
    
    dest_start = rel_beep_start + params.lpc_order
    dest_end = dest_start + replacement_length
    
    if dest_end <= len(whitened):
        whitened[dest_start:dest_end] = replacement_region
    
    restored_result = lfilter([1.0], lpc_coeffs, whitened)
    restored = np.asarray(restored_result).flatten()
    
    copy_start = params.lpc_order
    copy_end = len(window) - params.lpc_order
    
    if copy_end > copy_start:
        audio_channel[window_start + copy_start:window_start + copy_end] = \
            restored[copy_start:copy_end]
    
    return audio_channel


def process_lpc(audio: np.ndarray, sample_rate: int, beat_positions: np.ndarray,
                beep_duration_ms: float, params: LPCParams) -> np.ndarray:
    beep_duration_samples = int(beep_duration_ms / 1000.0 * sample_rate)
    result = audio.copy()
    
    for beat_pos in beat_positions:
        if beat_pos >= len(result):
            break
        result = remove_beep_lpc(result, beat_pos, beep_duration_samples, params)
    
    return result


# --- Janssen-TF Algorithm ---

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


def janssen_inpaint_gap(signal: np.ndarray, gap_start: int, gap_end: int,
                        params: JanssenTFParams) -> np.ndarray:
    n = len(signal)
    gap_len = gap_end - gap_start
    
    if gap_len <= 0:
        return signal
    
    result = signal.copy()
    
    ctx_before = signal[max(0, gap_start - params.ar_order * 2):gap_start]
    ctx_after = signal[gap_end:min(n, gap_end + params.ar_order * 2)]
    
    if len(ctx_before) < params.ar_order // 2 or len(ctx_after) < params.ar_order // 2:
        result[gap_start:gap_end] = np.linspace(
            signal[max(0, gap_start - 1)],
            signal[min(n - 1, gap_end)],
            gap_len
        )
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


def process_janssen(audio: np.ndarray, sample_rate: int, beat_positions: np.ndarray,
                    beep_duration_ms: float, params: JanssenTFParams) -> np.ndarray:
    beep_duration_samples = int(beep_duration_ms / 1000.0 * sample_rate)
    result = audio.copy()
    
    for beat_pos in beat_positions:
        if beat_pos >= len(result):
            break
        gap_start = int(beat_pos)
        gap_end = min(int(beat_pos + beep_duration_samples), len(result))
        result = janssen_inpaint_gap(result, gap_start, gap_end, params)
    
    return result


# ============================================================================
# SAMPLE GENERATION
# ============================================================================

def generate_sample_filename(source: str, algorithm: str, params: Dict[str, Any]) -> str:
    """Generate filename following naming convention."""
    source_base = os.path.splitext(os.path.basename(source))[0].lower()
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    
    # Build param string
    param_parts = []
    param_abbrev = {
        'beep_duration_ms': 'beep',
        'lpc_order': 'order',
        'ar_order': 'ar',
        'outer_iterations': 'iter',
        'n_fft': 'nfft',
        'hop_length': 'hop',
        'pre_window': 'pre',
        'post_extension': 'post',
    }
    
    for key, value in sorted(params.items()):
        abbrev = param_abbrev.get(key, key[:4])
        if isinstance(value, float):
            param_parts.append(f"{abbrev}-{value:.0f}")
        else:
            param_parts.append(f"{abbrev}-{value}")
    
    param_str = "_".join(param_parts)
    return f"{source_base}_{algorithm}_{param_str}_{timestamp}.wav"


def generate_sample(source_path: str, sample_rate: int, audio: np.ndarray, 
                    original_dtype: np.dtype, algorithm: str, 
                    beat_positions: np.ndarray, beep_duration_ms: float,
                    params: Dict[str, Any], samples_dir: str) -> str:
    """Generate a processed sample and save to samples directory."""
    
    # Process based on algorithm
    if algorithm == 'lpc':
        lpc_params = LPCParams(
            lpc_order=params.get('lpc_order', 256),
            pre_window=params.get('pre_window', 2000),
            post_extension=params.get('post_extension', 1024)
        )
        if audio.ndim == 1:
            processed = process_lpc(audio, sample_rate, beat_positions, beep_duration_ms, lpc_params)
        else:
            processed = audio.copy()
            for ch in range(audio.shape[1]):
                processed[:, ch] = process_lpc(audio[:, ch], sample_rate, beat_positions, 
                                               beep_duration_ms, lpc_params)
    else:  # janssen
        janssen_params = JanssenTFParams(
            ar_order=params.get('ar_order', 128),
            outer_iterations=params.get('outer_iterations', 5),
            n_fft=params.get('n_fft', 1024),
            hop_length=params.get('hop_length', 256)
        )
        if audio.ndim == 1:
            processed = process_janssen(audio, sample_rate, beat_positions, beep_duration_ms, janssen_params)
        else:
            processed = audio.copy()
            for ch in range(audio.shape[1]):
                processed[:, ch] = process_janssen(audio[:, ch], sample_rate, beat_positions,
                                                   beep_duration_ms, janssen_params)
    
    # Generate filename and save
    all_params = {'beep_duration_ms': beep_duration_ms, **params}
    filename = generate_sample_filename(source_path, algorithm, all_params)
    filepath = os.path.join(samples_dir, filename)
    
    save_audio(filepath, sample_rate, processed, original_dtype)
    return filepath


# ============================================================================
# TERMINAL UI
# ============================================================================

class AudioPlayer:
    """Audio player using sounddevice with OutputStream for safe stop/start."""
    
    def __init__(self, sample_rate: int):
        self.sample_rate = sample_rate
        self.current_audio = None
        self.is_playing = False
        self._stream = None
        self._position = 0
        self._lock = threading.Lock()
    
    def _audio_callback(self, outdata, frames, time_info, status):
        """Callback for audio stream."""
        with self._lock:
            if self.current_audio is None or not self.is_playing:
                outdata.fill(0)
                return
            
            remaining = len(self.current_audio) - self._position
            if remaining <= 0:
                outdata.fill(0)
                self.is_playing = False
                return
            
            chunk_size = min(frames, remaining)
            audio_chunk = self.current_audio[self._position:self._position + chunk_size]
            
            # Handle mono/stereo
            if audio_chunk.ndim == 1:
                outdata[:chunk_size, 0] = audio_chunk
                if outdata.shape[1] > 1:
                    outdata[:chunk_size, 1] = audio_chunk
            else:
                outdata[:chunk_size] = audio_chunk[:, :outdata.shape[1]]
            
            # Zero-fill remainder if needed
            if chunk_size < frames:
                outdata[chunk_size:] = 0
            
            self._position += chunk_size
    
    def _ensure_stream(self, channels: int):
        """Create or recreate the audio stream."""
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
        
        self._stream = sd.OutputStream(
            samplerate=self.sample_rate,
            channels=channels,
            callback=self._audio_callback,
            blocksize=2048
        )
        self._stream.start()
    
    def play(self, audio: np.ndarray):
        """Play audio from the beginning."""
        with self._lock:
            self.current_audio = audio.copy()
            self._position = 0
            self.is_playing = True
        
        channels = 2 if audio.ndim > 1 else 2
        if self._stream is None or not self._stream.active:
            self._ensure_stream(channels)
    
    def stop(self):
        """Stop/pause playback."""
        with self._lock:
            self.is_playing = False
            self._position = 0
    
    def toggle(self, audio: np.ndarray):
        """Toggle play/pause. If playing, stop. If stopped, play from start."""
        if self.is_playing:
            self.stop()
        else:
            self.play(audio)
    
    def cleanup(self):
        """Clean up resources."""
        self.stop()
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None


def get_key():
    """Get a single keypress."""
    if not HAS_TERMIOS:
        return input()
    
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        ch = sys.stdin.read(1)
        
        # Handle escape sequences (arrow keys)
        if ch == '\x1b':
            ch2 = sys.stdin.read(1)
            if ch2 == '[':
                ch3 = sys.stdin.read(1)
                if ch3 == 'D':
                    return 'left'
                elif ch3 == 'C':
                    return 'right'
                elif ch3 == 'A':
                    return 'up'
                elif ch3 == 'B':
                    return 'down'
        
        return ch
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)


def clear_screen():
    """Clear terminal screen."""
    print("\033[2J\033[H", end="")


def print_ui(current_sample: str, sample_a_name: str, sample_b_name: str, 
             round_num: int, param_name: str, value_a: float, value_b: float,
             history: List[Dict], is_playing: bool):
    """Print the current UI state."""
    clear_screen()
    
    print("=" * 60)
    print("  A/B PARAMETER TUNER - Binary Search via Listening")
    print("=" * 60)
    print()
    print(f"  Round {round_num} | Tuning: {param_name}")
    print()
    print("  ┌─────────────────────────────────────────────────────┐")
    
    # Sample A
    a_marker = "▶ " if current_sample == 'A' else "  "
    a_selected = "[SELECTED]" if current_sample == 'A' else ""
    print(f"  │ {a_marker}A: {param_name}={value_a:<8.1f} {a_selected:>20} │")
    
    # Sample B  
    b_marker = "▶ " if current_sample == 'B' else "  "
    b_selected = "[SELECTED]" if current_sample == 'B' else ""
    print(f"  │ {b_marker}B: {param_name}={value_b:<8.1f} {b_selected:>20} │")
    
    print("  └─────────────────────────────────────────────────────┘")
    print()
    
    # Playback status
    status = "🔊 Playing..." if is_playing else "⏸  Paused"
    print(f"  Status: {status}")
    print()
    
    # History
    if history:
        print("  History:")
        for h in history[-5:]:  # Show last 5 rounds
            print(f"    Round {h['round']}: {h['value_a']:.1f} vs {h['value_b']:.1f} → Winner: {h['winner']:.1f}")
        print()
    
    # Controls
    print("  Controls:")
    print("    ← →     Switch between A and B (stops playback)")
    print("    Space   Play/Pause current sample")
    print("    Enter   Select current sample as winner")
    print("    q       Quit")
    print()


# ============================================================================
# BISECT LOGIC
# ============================================================================

def bisect_tune(source_path: str, bpm: float, duration: float,
                algorithm: str, param_name: str, 
                param_range: Tuple[float, float],
                fixed_params: Dict[str, Any],
                samples_dir: str, tolerance: float = 5.0) -> Optional[float]:
    """
    Binary search through parameter space using A/B listening tests.
    
    Returns the winning parameter value.
    """
    if not HAS_SOUNDDEVICE:
        print("ERROR: sounddevice not installed. Run: pip install sounddevice")
        return None
    
    if not HAS_TERMIOS:
        print("ERROR: termios not available (Windows not supported for interactive mode)")
        return None
    
    # Load source audio
    print(f"Loading {source_path}...")
    sample_rate, full_audio, original_dtype = load_audio(source_path)
    
    # Trim to duration
    max_samples = int(duration * sample_rate)
    if full_audio.ndim == 1:
        audio = full_audio[:max_samples]
    else:
        audio = full_audio[:max_samples, :]
    
    # Get beat positions
    beat_positions = get_beat_positions(sample_rate, bpm, duration)
    
    # Initialize player
    player = AudioPlayer(sample_rate)
    
    # Session tracking
    session = TuningSession(
        source_file=source_path,
        bpm=bpm,
        duration=duration,
        parameter=param_name,
        algorithm=algorithm
    )
    
    # Bisect state
    low, high = param_range
    round_num = 0
    
    # Ensure naming convention file exists
    naming_path = os.path.join(samples_dir, "NAMING.txt")
    if not os.path.exists(naming_path):
        with open(naming_path, 'w') as f:
            f.write(NAMING_CONVENTION)
    
    while high - low > tolerance:
        round_num += 1
        
        # Always compare two points that divide the range into thirds
        # This is proper bisection for preference-based optimization
        third = (high - low) / 3
        value_a = low + third
        value_b = high - third
        
        print(f"\nRound {round_num}: Generating samples...")
        print(f"  Range: [{low:.1f}, {high:.1f}]")
        print(f"  A: {param_name}={value_a:.1f}")
        print(f"  B: {param_name}={value_b:.1f}")
        
        # Generate samples
        params_a = {**fixed_params, param_name: value_a}
        params_b = {**fixed_params, param_name: value_b}
        
        # Determine beep_duration_ms for each sample
        if param_name == 'beep_duration_ms':
            beep_a = value_a
            beep_b = value_b
        else:
            beep_a = fixed_params.get('beep_duration_ms', 80)
            beep_b = fixed_params.get('beep_duration_ms', 80)
        
        path_a = generate_sample(source_path, sample_rate, audio, original_dtype,
                                  algorithm, beat_positions, beep_a,
                                  params_a, samples_dir)
        
        path_b = generate_sample(source_path, sample_rate, audio, original_dtype,
                                  algorithm, beat_positions, beep_b,
                                  params_b, samples_dir)
        
        print(f"  Generated: {os.path.basename(path_a)}")
        print(f"  Generated: {os.path.basename(path_b)}")
        
        # Load generated samples for playback
        _, audio_a, _ = load_audio(path_a)
        _, audio_b, _ = load_audio(path_b)
        
        # Interactive selection
        current = 'A'
        selected = None
        
        while selected is None:
            print_ui(current, os.path.basename(path_a), os.path.basename(path_b),
                    round_num, param_name, value_a, value_b, 
                    session.history, player.is_playing)
            
            key = get_key()
            
            if key == 'q':
                player.cleanup()
                print("\nQuitting...")
                return None
            elif key == 'left':
                current = 'A'
                player.stop()  # Stop when switching
            elif key == 'right':
                current = 'B'
                player.stop()  # Stop when switching
            elif key == ' ':
                # Toggle play/pause for current sample
                if current == 'A':
                    player.toggle(audio_a)
                else:
                    player.toggle(audio_b)
            elif key == '\r' or key == '\n':
                # Select winner
                selected = current
                player.stop()
        
        # Record result
        winner_value = value_a if selected == 'A' else value_b
        session.add_round(value_a, value_b, winner_value)
        
        # Update range: eliminate the third that lost
        if selected == 'A':
            # Winner was the lower value, eliminate upper third
            high = value_b
        else:
            # Winner was the higher value, eliminate lower third
            low = value_a
    
    # Final result
    final_value = (low + high) / 2
    uncertainty = (high - low) / 2
    session.winner = {
        'parameter': param_name,
        'value': final_value,
        'uncertainty': uncertainty,
        'algorithm': algorithm
    }
    
    # Save session
    session_path = os.path.join(samples_dir, f"session_{datetime.now().strftime('%Y%m%d-%H%M%S')}.json")
    session.save(session_path)
    
    clear_screen()
    print("=" * 60)
    print("  TUNING COMPLETE")
    print("=" * 60)
    print()
    print(f"  Winner: {param_name} = {final_value:.1f} ± {uncertainty:.1f}")
    print(f"  Algorithm: {algorithm}")
    print(f"  Rounds: {round_num}")
    print()
    print(f"  Session saved: {session_path}")
    print()
    
    player.cleanup()
    return final_value


def algorithm_shootout(source_path: str, bpm: float, duration: float,
                       beep_duration_ms: float, samples_dir: str,
                       lpc_params: Dict[str, Any],
                       janssen_params: Dict[str, Any]) -> Optional[str]:
    """
    Head-to-head comparison between LPC and Janssen algorithms.
    Returns the winning algorithm name.
    """
    if not HAS_SOUNDDEVICE or not HAS_TERMIOS:
        print("ERROR: Required dependencies not available")
        return None
    
    print(f"Loading {source_path}...")
    sample_rate, full_audio, original_dtype = load_audio(source_path)
    
    max_samples = int(duration * sample_rate)
    if full_audio.ndim == 1:
        audio = full_audio[:max_samples]
    else:
        audio = full_audio[:max_samples, :]
    
    beat_positions = get_beat_positions(sample_rate, bpm, duration)
    
    print("\nGenerating LPC sample...")
    path_lpc = generate_sample(source_path, sample_rate, audio, original_dtype,
                                'lpc', beat_positions, beep_duration_ms,
                                lpc_params, samples_dir)
    
    print("Generating Janssen sample...")
    path_janssen = generate_sample(source_path, sample_rate, audio, original_dtype,
                                    'janssen', beat_positions, beep_duration_ms,
                                    janssen_params, samples_dir)
    
    print(f"  LPC: {os.path.basename(path_lpc)}")
    print(f"  Janssen: {os.path.basename(path_janssen)}")
    
    # Load for playback
    _, audio_lpc, _ = load_audio(path_lpc)
    _, audio_janssen, _ = load_audio(path_janssen)
    
    player = AudioPlayer(sample_rate)
    
    current = 'A'  # A = LPC, B = Janssen
    selected = None
    
    while selected is None:
        clear_screen()
        print("=" * 60)
        print("  ALGORITHM SHOOTOUT: LPC vs Janssen-TF")
        print("=" * 60)
        print()
        print(f"  beep_duration_ms = {beep_duration_ms}")
        print()
        
        a_marker = "▶ " if current == 'A' else "  "
        b_marker = "▶ " if current == 'B' else "  "
        
        print("  ┌─────────────────────────────────────────────────────┐")
        print(f"  │ {a_marker}A: LPC Algorithm                               │")
        print(f"  │    order={lpc_params.get('lpc_order', 256)}, pre={lpc_params.get('pre_window', 2000)}, post={lpc_params.get('post_extension', 1024)}")
        print(f"  │                                                     │")
        print(f"  │ {b_marker}B: Janssen-TF Algorithm                         │")
        print(f"  │    ar={janssen_params.get('ar_order', 128)}, iter={janssen_params.get('outer_iterations', 5)}, nfft={janssen_params.get('n_fft', 1024)}")
        print("  └─────────────────────────────────────────────────────┘")
        print()
        
        status = "🔊 Playing..." if player.is_playing else "⏸  Paused"
        print(f"  Status: {status}")
        print()
        print("  Controls: ← → Switch | Space Play/Pause | Enter Select | q Quit")
        print()
        
        key = get_key()
        
        if key == 'q':
            player.cleanup()
            return None
        elif key == 'left':
            current = 'A'
            player.stop()  # Stop when switching
        elif key == 'right':
            current = 'B'
            player.stop()  # Stop when switching
        elif key == ' ':
            if current == 'A':
                player.toggle(audio_lpc)
            else:
                player.toggle(audio_janssen)
        elif key == '\r' or key == '\n':
            selected = current
            player.stop()
    
    winner = 'lpc' if selected == 'A' else 'janssen'
    
    player.cleanup()
    clear_screen()
    print("=" * 60)
    print(f"  WINNER: {winner.upper()}")
    print("=" * 60)
    print()
    
    return winner


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='A/B Parameter Tuner for Click Removal',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Tune beep_duration for LPC algorithm
  python ab_tuner.py Ian.wav --bpm 145 --algo lpc --param beep_duration_ms --range 60 200
  
  # Tune ar_order for Janssen algorithm  
  python ab_tuner.py Ian.wav --bpm 145 --algo janssen --param ar_order --range 64 512
  
  # Head-to-head: LPC vs Janssen
  python ab_tuner.py Ian.wav --bpm 145 --shootout --beep 100
        """
    )
    
    parser.add_argument('input', help='Input WAV file')
    parser.add_argument('--bpm', type=float, default=145, help='BPM (default: 145)')
    parser.add_argument('--duration', type=float, default=60, help='Duration in seconds (default: 60)')
    parser.add_argument('--algo', choices=['lpc', 'janssen'], default='lpc',
                        help='Algorithm to tune (default: lpc)')
    parser.add_argument('--param', type=str, default='beep_duration_ms',
                        help='Parameter to tune (default: beep_duration_ms)')
    parser.add_argument('--range', type=float, nargs=2, metavar=('MIN', 'MAX'),
                        default=[60, 200], help='Parameter range (default: 60 200)')
    parser.add_argument('--tolerance', type=float, default=5,
                        help='Stop when range < tolerance (default: 5)')
    parser.add_argument('--beep', type=float, default=80,
                        help='Fixed beep_duration_ms when tuning other params (default: 80)')
    parser.add_argument('--shootout', action='store_true',
                        help='Compare LPC vs Janssen head-to-head')
    parser.add_argument('--samples-dir', type=str, default='samples',
                        help='Directory for generated samples (default: samples)')
    
    # Algorithm-specific fixed params (defaults match standalone scripts)
    parser.add_argument('--lpc-order', type=int, default=512)
    parser.add_argument('--lpc-pre', type=int, default=4000)
    parser.add_argument('--lpc-post', type=int, default=2048)
    parser.add_argument('--janssen-ar', type=int, default=128)
    parser.add_argument('--janssen-iter', type=int, default=5)
    parser.add_argument('--janssen-nfft', type=int, default=1024)
    parser.add_argument('--janssen-hop', type=int, default=256)
    
    args = parser.parse_args()
    
    # Ensure samples directory exists
    os.makedirs(args.samples_dir, exist_ok=True)
    
    # Fixed params
    lpc_params = {
        'lpc_order': args.lpc_order,
        'pre_window': args.lpc_pre,
        'post_extension': args.lpc_post,
    }
    
    janssen_params = {
        'ar_order': args.janssen_ar,
        'outer_iterations': args.janssen_iter,
        'n_fft': args.janssen_nfft,
        'hop_length': args.janssen_hop,
    }
    
    if args.shootout:
        # Algorithm comparison mode
        winner = algorithm_shootout(
            args.input, args.bpm, args.duration, args.beep,
            args.samples_dir, lpc_params, janssen_params
        )
        if winner:
            print(f"Selected algorithm: {winner}")
    else:
        # Parameter tuning mode
        fixed_params = lpc_params if args.algo == 'lpc' else janssen_params
        fixed_params['beep_duration_ms'] = args.beep
        
        # Remove the param we're tuning from fixed params
        if args.param in fixed_params:
            del fixed_params[args.param]
        
        result = bisect_tune(
            args.input, args.bpm, args.duration,
            args.algo, args.param, tuple(args.range),
            fixed_params, args.samples_dir, args.tolerance
        )
        
        if result is not None:
            print(f"Optimal {args.param}: {result:.1f}")


if __name__ == '__main__':
    main()
