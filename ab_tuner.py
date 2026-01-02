#!/usr/bin/env python3
"""
A/B Parameter Tuner for Click Removal Algorithms

Ternary search through parameter space using human listening tests.
Supports LPC, Janssen, and Spectral algorithms.

Controls:
  ← → : Switch between Sample A and Sample B
  Space: Play/Pause current sample
  Enter: Select current sample as winner
  q    : Quit
"""

import argparse
import json
import math
import os
import sys
import threading
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import List, Dict, Any, Optional, Tuple, Type

import numpy as np

from click_remover import ClickRemover, load_audio, save_audio, get_beat_positions
from lpc_click_remover import LPCClickRemover
from janssen_click_remover import JanssenClickRemover
from spectral_click_remover import SpectralClickRemover

try:
    import sounddevice as sd

    HAS_SOUNDDEVICE = True
except ImportError:
    HAS_SOUNDDEVICE = False

try:
    import termios
    import tty

    HAS_TERMIOS = True
except ImportError:
    HAS_TERMIOS = False


ALGORITHMS: Dict[str, Type[ClickRemover]] = {
    "lpc": LPCClickRemover,
    "janssen": JanssenClickRemover,
    "spectral": SpectralClickRemover,
}


@dataclass
class TuningSession:
    source_file: str
    bpm: float
    duration: float
    parameter: str
    algorithm: str
    history: List[Dict[str, Any]] = field(default_factory=list)
    winner: Optional[Dict[str, Any]] = None
    started_at: str = field(default_factory=lambda: datetime.now().isoformat())

    def add_round(self, value_a: float, value_b: float, winner_value: float):
        self.history.append(
            {
                "round": len(self.history) + 1,
                "value_a": value_a,
                "value_b": value_b,
                "winner": winner_value,
            }
        )

    def save(self, path: str):
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)


class AudioPlayer:
    def __init__(self, sample_rate: int):
        self.sample_rate = sample_rate
        self.current_audio = None
        self.is_playing = False
        self._stream = None
        self._position = 0
        self._lock = threading.Lock()

    def _audio_callback(self, outdata, frames, time_info, status):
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
            audio_chunk = self.current_audio[
                self._position : self._position + chunk_size
            ]

            if audio_chunk.ndim == 1:
                outdata[:chunk_size, 0] = audio_chunk
                if outdata.shape[1] > 1:
                    outdata[:chunk_size, 1] = audio_chunk
            else:
                outdata[:chunk_size] = audio_chunk[:, : outdata.shape[1]]

            if chunk_size < frames:
                outdata[chunk_size:] = 0

            self._position += chunk_size

    def _ensure_stream(self, channels: int):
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
            blocksize=2048,
        )
        self._stream.start()

    def play(self, audio: np.ndarray):
        with self._lock:
            self.current_audio = audio.copy()
            self._position = 0
            self.is_playing = True

        channels = 2
        if self._stream is None or not self._stream.active:
            self._ensure_stream(channels)

    def stop(self):
        with self._lock:
            self.is_playing = False
            self._position = 0

    def toggle(self, audio: np.ndarray):
        if self.is_playing:
            self.stop()
        else:
            self.play(audio)

    def cleanup(self):
        self.stop()
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None


def get_key():
    if not HAS_TERMIOS:
        return input()

    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        ch = sys.stdin.read(1)

        if ch == "\x1b":
            ch2 = sys.stdin.read(1)
            if ch2 == "[":
                ch3 = sys.stdin.read(1)
                if ch3 == "D":
                    return "left"
                elif ch3 == "C":
                    return "right"
                elif ch3 == "A":
                    return "up"
                elif ch3 == "B":
                    return "down"
        return ch
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)


def clear_screen():
    print("\033[2J\033[H", end="")


def print_ui(
    current_sample: str,
    round_num: int,
    total_rounds: int,
    param_name: str,
    value_a: float,
    value_b: float,
    history: List[Dict],
    is_playing: bool,
    algorithm: str,
):
    clear_screen()

    print("=" * 60)
    print(f"  A/B PARAMETER TUNER - {algorithm.upper()}")
    print("=" * 60)
    print()
    print(f"  Round {round_num}/{total_rounds} | Tuning: {param_name}")
    print()
    print("  ┌─────────────────────────────────────────────────────┐")

    a_marker = "▶ " if current_sample == "A" else "  "
    a_selected = "[SELECTED]" if current_sample == "A" else ""
    print(f"  │ {a_marker}A: {param_name}={value_a:<8.1f} {a_selected:>20} │")

    b_marker = "▶ " if current_sample == "B" else "  "
    b_selected = "[SELECTED]" if current_sample == "B" else ""
    print(f"  │ {b_marker}B: {param_name}={value_b:<8.1f} {b_selected:>20} │")

    print("  └─────────────────────────────────────────────────────┘")
    print()

    status = "Playing..." if is_playing else "Paused"
    print(f"  Status: {status}")
    print()

    if history:
        print("  History:")
        for h in history[-5:]:
            print(
                f"    Round {h['round']}: {h['value_a']:.1f} vs {h['value_b']:.1f} -> {h['winner']:.1f}"
            )
        print()

    print("  Controls: ↑↓ or ←→ Switch | Space Play/Pause | Enter Select | q Quit")
    print()


def generate_sample_filename(
    source: str, algorithm: str, params: Dict[str, Any]
) -> str:
    source_base = os.path.splitext(os.path.basename(source))[0].lower()
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")

    param_abbrev = {
        "beep_duration_ms": "beep",
        "lpc_order": "order",
        "ar_order": "ar",
        "outer_iterations": "iter",
        "n_fft": "nfft",
        "hop_length": "hop",
        "pre_window": "pre",
        "post_extension": "post",
        "freq_bandwidth": "bw",
        "attenuation_db": "att",
    }

    param_parts = []
    for key, value in sorted(params.items()):
        abbrev = param_abbrev.get(key, key[:4])
        if isinstance(value, float):
            param_parts.append(f"{abbrev}-{value:.0f}")
        else:
            param_parts.append(f"{abbrev}-{value}")

    param_str = "_".join(param_parts)
    return f"{source_base}_{algorithm}_{param_str}_{timestamp}.wav"


def create_remover(algorithm: str, params: Dict[str, Any]) -> ClickRemover:
    cls = ALGORITHMS[algorithm]

    # Filter params to only those accepted by this remover
    tunable = cls.tunable_params()
    valid_params = {}

    # Map common param names to class-specific names
    for key, value in params.items():
        if key in tunable or key in ["beep_duration_ms"]:
            valid_params[key] = value

    # Remove beep_duration_ms as it's passed separately to process()
    valid_params.pop("beep_duration_ms", None)

    return cls(**valid_params)


def generate_sample(
    source_path: str,
    sample_rate: int,
    audio: np.ndarray,
    original_dtype: np.dtype,
    algorithm: str,
    beat_positions: np.ndarray,
    beep_duration_ms: float,
    params: Dict[str, Any],
    samples_dir: str,
) -> str:
    remover = create_remover(algorithm, params)
    remover.set_params(beep_duration_ms=beep_duration_ms)
    print(f"    Params: {remover.get_params()}")
    processed = remover.process(audio, sample_rate, beat_positions, beep_duration_ms)

    all_params = {"beep_duration_ms": beep_duration_ms, **params}
    filename = generate_sample_filename(source_path, algorithm, all_params)
    filepath = os.path.join(samples_dir, filename)

    save_audio(filepath, sample_rate, processed, original_dtype)
    return filepath


def bisect_tune(
    source_path: str,
    bpm: float,
    duration: float,
    algorithm: str,
    param_name: str,
    param_range: Tuple[float, float],
    fixed_params: Dict[str, Any],
    samples_dir: str,
    logs_dir: str,
    tolerance: float = 5.0,
) -> Optional[float]:
    if not HAS_SOUNDDEVICE:
        print("ERROR: sounddevice not installed. Run: pip install sounddevice")
        return None

    if not HAS_TERMIOS:
        print("ERROR: termios not available (Windows not supported)")
        return None

    print(f"Loading {source_path}...")
    sample_rate, full_audio, original_dtype = load_audio(source_path)

    max_samples = int(duration * sample_rate)
    if full_audio.ndim == 1:
        audio = full_audio[:max_samples]
    else:
        audio = full_audio[:max_samples, :]

    beat_positions = get_beat_positions(sample_rate, bpm, duration)

    player = AudioPlayer(sample_rate)

    session = TuningSession(
        source_file=source_path,
        bpm=bpm,
        duration=duration,
        parameter=param_name,
        algorithm=algorithm,
    )

    low, high = param_range
    round_num = 0
    total_rounds = math.ceil(math.log((high - low) / tolerance) / math.log(1.5))

    while high - low > tolerance:
        round_num += 1

        third = (high - low) / 3
        value_a = low + third
        value_b = high - third

        int_params = {
            "lpc_order",
            "pre_window",
            "post_extension",
            "ar_order",
            "outer_iterations",
            "n_fft",
            "hop_length",
            "fade_bins",
        }
        if param_name in int_params:
            value_a = int(round(value_a))
            value_b = int(round(value_b))

        print(f"\nRound {round_num}/{total_rounds}: Generating samples...")
        print(f"  Range: [{low:.1f}, {high:.1f}]")
        print(f"  A: {param_name}={value_a:.1f}")
        print(f"  B: {param_name}={value_b:.1f}")

        params_a = {**fixed_params, param_name: value_a}
        params_b = {**fixed_params, param_name: value_b}

        beep_a = (
            value_a
            if param_name == "beep_duration_ms"
            else fixed_params.get("beep_duration_ms", 80)
        )
        beep_b = (
            value_b
            if param_name == "beep_duration_ms"
            else fixed_params.get("beep_duration_ms", 80)
        )

        path_a = generate_sample(
            source_path,
            sample_rate,
            audio,
            original_dtype,
            algorithm,
            beat_positions,
            beep_a,
            params_a,
            samples_dir,
        )

        path_b = generate_sample(
            source_path,
            sample_rate,
            audio,
            original_dtype,
            algorithm,
            beat_positions,
            beep_b,
            params_b,
            samples_dir,
        )

        print(f"  Generated: {os.path.basename(path_a)}")
        print(f"  Generated: {os.path.basename(path_b)}")

        _, audio_a, _ = load_audio(path_a)
        _, audio_b, _ = load_audio(path_b)

        current = "A"
        selected = None

        while selected is None:
            print_ui(
                current,
                round_num,
                total_rounds,
                param_name,
                value_a,
                value_b,
                session.history,
                player.is_playing,
                algorithm,
            )

            key = get_key()

            if key == "q":
                player.cleanup()
                print("\nQuitting...")
                return None
            elif key in ["left", "up"]:
                current = "A"
                player.stop()
            elif key in ["right", "down"]:
                current = "B"
                player.stop()
            elif key == " ":
                if current == "A":
                    player.toggle(audio_a)
                else:
                    player.toggle(audio_b)
            elif key in ["\r", "\n"]:
                selected = current
                player.stop()

        winner_value = value_a if selected == "A" else value_b
        session.add_round(value_a, value_b, winner_value)

        if selected == "A":
            high = value_b
        else:
            low = value_a

    final_value = (low + high) / 2
    uncertainty = (high - low) / 2
    session.winner = {
        "parameter": param_name,
        "value": final_value,
        "uncertainty": uncertainty,
        "algorithm": algorithm,
    }

    session_path = os.path.join(
        logs_dir, f"session_{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
    )
    session.save(session_path)

    clear_screen()
    print("=" * 60)
    print("  TUNING COMPLETE")
    print("=" * 60)
    print()
    print(f"  Winner: {param_name} = {final_value:.1f} +/- {uncertainty:.1f}")
    print(f"  Algorithm: {algorithm}")
    print(f"  Rounds: {round_num}")
    print()
    print(f"  Session saved: {session_path}")
    print()

    player.cleanup()
    return final_value


def algorithm_shootout(
    source_path: str,
    bpm: float,
    duration: float,
    beep_duration_ms: float,
    samples_dir: str,
    algo_params: Dict[str, Dict[str, Any]],
) -> Optional[str]:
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

    algorithms_to_compare = list(algo_params.keys())

    print("\nGenerating samples for each algorithm...")
    paths = {}
    audios = {}

    for algo in algorithms_to_compare:
        print(f"  Generating {algo}...")
        path = generate_sample(
            source_path,
            sample_rate,
            audio,
            original_dtype,
            algo,
            beat_positions,
            beep_duration_ms,
            algo_params[algo],
            samples_dir,
        )
        paths[algo] = path
        _, audios[algo], _ = load_audio(path)
        print(f"    -> {os.path.basename(path)}")

    player = AudioPlayer(sample_rate)

    current_idx = 0
    selected = None

    while selected is None:
        current_algo = algorithms_to_compare[current_idx]

        clear_screen()
        print("=" * 60)
        print("  ALGORITHM SHOOTOUT")
        print("=" * 60)
        print()
        print(f"  beep_duration_ms = {beep_duration_ms}")
        print()
        print("  ┌─────────────────────────────────────────────────────┐")

        for i, algo in enumerate(algorithms_to_compare):
            marker = "▶ " if i == current_idx else "  "
            params_str = str(algo_params[algo])[:40]
            print(f"  │ {marker}{algo.upper():12} {params_str:>30} │")

        print("  └─────────────────────────────────────────────────────┘")
        print()

        status = "Playing..." if player.is_playing else "Paused"
        print(f"  Status: {status} ({current_algo})")
        print()
        print("  Controls: ↑↓ or ←→ Switch | Space Play/Pause | Enter Select | q Quit")
        print()

        key = get_key()

        if key == "q":
            player.cleanup()
            return None
        elif key in ["left", "up"]:
            current_idx = (current_idx - 1) % len(algorithms_to_compare)
            player.stop()
        elif key in ["right", "down"]:
            current_idx = (current_idx + 1) % len(algorithms_to_compare)
            player.stop()
        elif key == " ":
            player.toggle(audios[algorithms_to_compare[current_idx]])
        elif key in ["\r", "\n"]:
            selected = algorithms_to_compare[current_idx]
            player.stop()

    player.cleanup()
    clear_screen()
    print("=" * 60)
    print(f"  WINNER: {selected.upper()}")
    print("=" * 60)
    print()

    return selected


def main():
    parser = argparse.ArgumentParser(
        description="A/B Parameter Tuner for Click Removal",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Tune beep_duration for LPC
  python ab_tuner.py Ian.wav --bpm 145 --algo lpc --param beep_duration_ms --range 60 200
  
  # Tune ar_order for Janssen
  python ab_tuner.py Ian.wav --bpm 145 --algo janssen --param ar_order --range 64 512
  
  # Tune freq_bandwidth for Spectral
  python ab_tuner.py Ian.wav --bpm 145 --algo spectral --param freq_bandwidth --range 50 200 \\
      --downbeat-freq 1540 --upbeat-freq 1140
  
  # Compare all algorithms
  python ab_tuner.py Ian.wav --bpm 145 --shootout --beep 100
  
  # List tunable parameters for an algorithm
  python ab_tuner.py --list-params janssen
        """,
    )

    parser.add_argument("input", nargs="?", help="Input WAV file")
    parser.add_argument("--bpm", type=float, default=145)
    parser.add_argument("--duration", type=float, default=60)
    parser.add_argument("--algo", choices=list(ALGORITHMS.keys()), default="lpc")
    parser.add_argument("--param", type=str, default="beep_duration_ms")
    parser.add_argument(
        "--range", type=float, nargs=2, metavar=("MIN", "MAX"), default=[60, 200]
    )
    parser.add_argument("--tolerance", type=float, default=5)
    parser.add_argument("--beep", type=float, default=80)
    parser.add_argument("--shootout", action="store_true")
    parser.add_argument("--samples-dir", type=str, default="samples")
    parser.add_argument("--logs-dir", type=str, default="logs")
    parser.add_argument(
        "--list-params",
        type=str,
        metavar="ALGO",
        help="List tunable params for algorithm",
    )

    # LPC params
    parser.add_argument(
        "--lpc-order",
        type=int,
        default=512,
        help="LPC model order. Higher = captures more spectral detail, but may overfit. Lower = smoother but may sound muffled",
    )
    parser.add_argument(
        "--lpc-pre",
        type=int,
        default=4000,
        help="Context samples before beep. More = better prediction but slower. Too few = reconstruction sounds unnatural",
    )
    parser.add_argument(
        "--lpc-post",
        type=int,
        default=2048,
        help="Blend samples after beep. More = smoother transition. Too few = audible discontinuity at edges",
    )

    # Janssen params
    parser.add_argument(
        "--ar-order",
        type=int,
        default=128,
        help="AR model order. Higher = captures complex tonal content. Lower = faster, works for simpler signals",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=5,
        help="Inpainting iterations. More = better convergence but diminishing returns. Too few = incomplete reconstruction",
    )

    # Spectral params
    parser.add_argument(
        "--downbeat-freq",
        type=float,
        default=1547.0,
        help="Downbeat beep frequency in Hz. Must match the actual beep pitch for effective removal",
    )
    parser.add_argument(
        "--upbeat-freq",
        type=float,
        default=1135.0,
        help="Upbeat beep frequency in Hz. Set same as downbeat if beep pitch is constant",
    )
    parser.add_argument(
        "--bandwidth",
        type=float,
        default=100.0,
        help="Frequency bandwidth to attenuate in Hz. Wider = removes more beep but may damage nearby music content",
    )
    parser.add_argument(
        "--attenuation",
        type=float,
        default=40.0,
        help="Attenuation amount in dB. Higher = more suppression. Too high may create unnatural holes in spectrum",
    )

    args = parser.parse_args()

    if args.list_params:
        algo = args.list_params
        if algo not in ALGORITHMS:
            print(f"Unknown algorithm: {algo}")
            print(f"Available: {', '.join(ALGORITHMS.keys())}")
            sys.exit(1)

        cls = ALGORITHMS[algo]
        print(f"\nTunable parameters for {algo}:")
        print("-" * 50)
        for param, (min_val, max_val, default) in cls.tunable_params().items():
            print(f"  {param:20} range=[{min_val}, {max_val}] default={default}")
        print()
        sys.exit(0)

    if not args.input:
        parser.print_help()
        sys.exit(1)

    os.makedirs(args.samples_dir, exist_ok=True)
    os.makedirs(args.logs_dir, exist_ok=True)

    lpc_params = {
        "lpc_order": args.lpc_order,
        "pre_window": args.lpc_pre,
        "post_extension": args.lpc_post,
    }

    janssen_params = {
        "ar_order": args.ar_order,
        "outer_iterations": args.iterations,
    }

    spectral_params = {
        "downbeat_freq": args.downbeat_freq,
        "upbeat_freq": args.upbeat_freq,
        "freq_bandwidth": args.bandwidth,
        "attenuation_db": args.attenuation,
    }

    if args.shootout:
        algo_params = {
            "lpc": lpc_params,
            "janssen": janssen_params,
            "spectral": spectral_params,
        }

        winner = algorithm_shootout(
            args.input,
            args.bpm,
            args.duration,
            args.beep,
            args.samples_dir,
            algo_params,
        )
        if winner:
            print(f"Selected algorithm: {winner}")
    else:
        if args.algo == "lpc":
            fixed_params = lpc_params.copy()
        elif args.algo == "janssen":
            fixed_params = janssen_params.copy()
        else:
            fixed_params = spectral_params.copy()

        fixed_params["beep_duration_ms"] = args.beep

        if args.param in fixed_params:
            del fixed_params[args.param]

        result = bisect_tune(
            args.input,
            args.bpm,
            args.duration,
            args.algo,
            args.param,
            tuple(args.range),
            fixed_params,
            args.samples_dir,
            args.logs_dir,
            args.tolerance,
        )

        if result is not None:
            print(f"Optimal {args.param}: {result:.1f}")


if __name__ == "__main__":
    main()
