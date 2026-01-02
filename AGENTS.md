# AGENTS.md - Guidelines for AI Coding Agents

## Project Overview

Audio click/metronome removal tools. Three algorithms (LPC, Janssen, Spectral) implemented as `ClickRemover` subclasses with a shared abstract base class, plus an A/B parameter tuner and automated parameter optimizer.

## Build/Run Commands

```bash
# Install dependencies
pip install -r requirements.txt

# Run individual algorithms
python lpc_click_remover.py input.wav output.wav --bpm 145
python janssen_click_remover.py input.wav output.wav --bpm 145
python spectral_click_remover.py input.wav output.wav --bpm 145 --downbeat-freq 1540 --upbeat-freq 1140

# With manual offset (if auto-detection fails)
python lpc_click_remover.py input.wav output.wav --bpm 145 --click-offset 47.1

# A/B parameter tuner (interactive)
python ab_tuner.py input.wav --bpm 145 --algo lpc --param beep_duration_ms --range 50 200
python ab_tuner.py input.wav --bpm 145 --shootout  # Compare all algorithms
python ab_tuner.py --list-params lpc

# Automated parameter optimizer (uses blind quality metrics)
python param_optimizer.py input.wav --bpm 145 --algo lpc
python param_optimizer.py input.wav --bpm 145 --compare-all
```

## No Tests

This project has no test suite. Verify changes by:

1. Running CLI scripts with `--help` to check argument parsing
2. Processing a sample audio file and listening to output
3. Using `ab_tuner.py --shootout` to compare algorithm outputs

## Project Structure

```
click_remover.py          # Base class + utilities (load_audio, save_audio, get_beat_positions)
lpc_click_remover.py      # LPCClickRemover - Linear Prediction Coefficient method
janssen_click_remover.py  # JanssenClickRemover - Time-frequency inpainting
spectral_click_remover.py # SpectralClickRemover - Frequency-targeted spectral subtraction
ab_tuner.py               # Interactive A/B parameter tuner with ternary search
param_optimizer.py        # Automated optimizer using differential evolution
eval_metrics.py           # Quality metrics (SNR, SI-SDR, LSD, blind metrics)
evaluator.py              # Evaluation harness for comparing algorithms
logs/                     # Session JSON files (gitignored except .gitkeep)
samples/                  # Generated audio samples (gitignored except .gitkeep, NAMING.txt)
```

## Code Style

### Imports

Order: stdlib → third-party → local. Group with blank lines.

```python
#!/usr/bin/env python3
import argparse
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
from scipy.signal import stft, istft

from click_remover import ClickRemover, ClickRemoverParams, load_audio, save_audio
```

### Type Hints

Always use type hints for function signatures:

```python
def process_channel(
    self,
    channel: np.ndarray,
    sample_rate: int,
    beat_positions: np.ndarray,
    beep_duration_ms: float,
) -> np.ndarray:
```

Use `typing` module: `Dict`, `Tuple`, `List`, `Optional`, `Any`.

### Dataclasses for Parameters

Each algorithm has a params dataclass inheriting from `ClickRemoverParams`:

```python
@dataclass
class LPCParams(ClickRemoverParams):
    lpc_order: int = 512
    pre_window: int = 4000
    post_extension: int = 2048
```

### Naming Conventions

- Classes: `PascalCase` (e.g., `LPCClickRemover`, `SpectralParams`)
- Functions/methods: `snake_case` (e.g., `process_channel`, `get_beat_positions`)
- Constants: `UPPER_SNAKE_CASE` (e.g., `ALGORITHMS`)
- Parameters: `snake_case` matching CLI args (e.g., `lpc_order` → `--lpc-order`)

### ClickRemover Subclass Pattern

Every algorithm must implement:

```python
class MyClickRemover(ClickRemover):
    def __init__(self, param1: int = default1, ...):
        self.params = MyParams(param1=param1, ...)

    def process_channel(self, channel, sample_rate, beat_positions, beep_duration_ms) -> np.ndarray:
        pass  # Core algorithm implementation

    def get_params(self) -> MyParams:
        return self.params

    def set_params(self, **kwargs):
        for key, value in kwargs.items():
            if hasattr(self.params, key):
                setattr(self.params, key, value)

    @classmethod
    def tunable_params(cls) -> Dict[str, Tuple[float, float, float]]:
        return {'param1': (min, max, default), ...}

    @classmethod
    def name(cls) -> str:
        return "myalgo"
```

### CLI Argument Pattern

Use `add_common_cli_args()` from `click_remover.py` for standard args, then add algorithm-specific args:

```python
def main():
    defaults = LPCParams()
    parser = argparse.ArgumentParser(...)
    add_common_cli_args(parser)  # Adds input, output, --bpm, --duration, --start, --click-offset, --beep-duration, --quiet
    parser.add_argument('--lpc-order', type=int, default=defaults.lpc_order,
        help=f'LPC model order (default: {defaults.lpc_order})')
```

### Error Handling

- Return original audio on processing errors (fail gracefully)
- Use bare `except Exception:` only for numerical edge cases

```python
try:
    lpc_coeffs = compute_lpc(clean_samples, params.lpc_order)
except Exception:
    return audio_channel  # Return unmodified on failure
```

### Audio Data Conventions

- Internal processing: `float64` normalized to `[-1, 1]`
- Preserve original dtype on save via `load_audio` → `save_audio` pattern
- Mono: 1D array `(samples,)`, Stereo: 2D array `(samples, channels)`

### Integer vs Float Parameters

Integer params are explicitly cast in tuners/optimizers:

```python
INT_PARAMS = {'lpc_order', 'pre_window', 'post_extension', 'ar_order',
              'outer_iterations', 'n_fft', 'hop_length', 'fade_bins'}
if param_name in INT_PARAMS:
    value = int(round(value))
```

## Adding a New Algorithm

1. Create `myalgo_click_remover.py` following the pattern above
2. Add to `ALGORITHMS` dict in `ab_tuner.py` and `param_optimizer.py`:
   ```python
   from myalgo_click_remover import MyAlgoClickRemover
   ALGORITHMS = {..., 'myalgo': MyAlgoClickRemover}
   ```
3. Add CLI params in `ab_tuner.py` main() and wire into `myalgo_params` dict

## Common Pitfalls

- **beep_duration_ms**: Passed to `process()` separately, not constructor. Call `set_params(beep_duration_ms=...)` to update params object for display.
- **Param key mismatch**: CLI args use dashes (`--lpc-order`), Python uses underscores (`lpc_order`). Argparse handles conversion.
- **tunable_params keys**: Must match constructor param names exactly for ab_tuner filtering to work.
- **click_offset**: Defaults to 0 if not provided. Auto-detection via `detect_click_offset()` is opt-in only.

## Output Directories

- `logs/`: Session JSON files from ab_tuner and param_optimizer (auto-created, gitignored)
- `samples/`: Generated audio samples from ab_tuner (auto-created, gitignored except NAMING.txt)
