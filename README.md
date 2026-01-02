# Click Remover

Audio tools for removing periodic click/metronome sounds from recorded music. Implements three different algorithms for removing beeps at known BPM intervals.

## Algorithms

| Algorithm    | Description                                                                                     | Best For                                  |
| ------------ | ----------------------------------------------------------------------------------------------- | ----------------------------------------- |
| **LPC**      | Linear Predictive Coding - reconstructs audio using surrounding context (Knapp & Bashir method) | General purpose, preserves transients     |
| **Janssen**  | Time-frequency inpainting with AR modeling                                                      | Longer beeps, tonal content               |
| **Spectral** | Frequency-targeted spectral subtraction                                                         | Known beep frequencies, minimal artifacts |

## Installation

```bash
pip install -r requirements.txt
```

Requirements: numpy, scipy, sounddevice (for A/B tuner)

## Usage

### Standalone Processing

Each algorithm can be run directly:

```bash
# LPC (recommended starting point)
python lpc_click_remover.py input.wav output.wav --bpm 145

# With manual offset (if auto-detection fails)
python lpc_click_remover.py input.wav output.wav --bpm 145 --click-offset 47.1

# Start processing from a specific position
python lpc_click_remover.py input.wav output.wav --bpm 145 --start 10.5

# Janssen
python janssen_click_remover.py input.wav output.wav --bpm 145

# Spectral (requires knowing beep frequencies)
python spectral_click_remover.py input.wav output.wav --bpm 145 \
    --downbeat-freq 1540 --upbeat-freq 1140
```

### Common CLI Arguments

All scripts share these arguments:

| Argument          | Description                                              |
| ----------------- | -------------------------------------------------------- |
| `--bpm`           | Beats per minute (default: 145)                          |
| `--duration`      | Duration to process in seconds (default: 60)             |
| `--start`         | Start position in seconds (default: 0)                   |
| `--click-offset`  | Manual click offset in ms. Defaults to 0 if not provided |
| `--beep-duration` | Beep duration in ms (default: 80)                        |
| `--quiet`         | Suppress progress output                                 |

### A/B Parameter Tuner

Interactive tool for finding optimal parameters using ternary search:

```bash
# Tune beep duration for LPC
python ab_tuner.py input.wav --bpm 145 --algo lpc --param beep_duration_ms --range 60 200

# Tune AR order for Janssen
python ab_tuner.py input.wav --bpm 145 --algo janssen --param ar_order --range 64 512

# Tune frequency bandwidth for Spectral
python ab_tuner.py input.wav --bpm 145 --algo spectral --param freq_bandwidth --range 50 200

# Compare all algorithms head-to-head
python ab_tuner.py input.wav --bpm 145 --shootout --beep 100

# List tunable parameters for an algorithm
python ab_tuner.py --list-params lpc
```

**Controls:**

- `←` `→` Switch between samples
- `Space` Play/Pause
- `Enter` Select winner
- `q` Quit

### As a Library

```python
from lpc_click_remover import LPCClickRemover
from click_remover import load_audio, save_audio, get_beat_positions

# Load audio
sample_rate, audio, dtype = load_audio("input.wav")
beat_positions = get_beat_positions(sample_rate, bpm=145, duration=60)

# Process
remover = LPCClickRemover(lpc_order=512)
result = remover.process(audio, sample_rate, beat_positions, beep_duration_ms=80)

# Save
save_audio("output.wav", sample_rate, result, dtype)
```

## Parameters

### LPC

| Parameter          | Range     | Default | Description                     |
| ------------------ | --------- | ------- | ------------------------------- |
| `beep_duration_ms` | 50-300    | 80      | Duration of beep to remove      |
| `lpc_order`        | 64-1024   | 512     | LPC model order                 |
| `pre_window`       | 1000-8000 | 4000    | Samples before beep for context |
| `post_extension`   | 512-4096  | 2048    | Samples after beep for blending |

### Janssen

| Parameter          | Range  | Default | Description                |
| ------------------ | ------ | ------- | -------------------------- |
| `beep_duration_ms` | 50-300 | 80      | Duration of beep to remove |
| `ar_order`         | 32-512 | 128     | AR model order             |
| `outer_iterations` | 1-20   | 5       | Inpainting iterations      |

### Spectral

| Parameter          | Range    | Default | Description                  |
| ------------------ | -------- | ------- | ---------------------------- |
| `beep_duration_ms` | 50-300   | 80      | Duration of beep to remove   |
| `downbeat_freq`    | 200-4000 | 1547    | Downbeat beep frequency (Hz) |
| `upbeat_freq`      | 200-4000 | 1135    | Upbeat beep frequency (Hz)   |
| `freq_bandwidth`   | 20-500   | 100     | Bandwidth to attenuate (Hz)  |
| `attenuation_db`   | 10-60    | 40      | Attenuation amount (dB)      |
