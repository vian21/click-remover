#!/usr/bin/env python3
"""
Audio Quality Metrics for Click Removal Evaluation

Mathematical implementations based on:
- Janssen 2.0 audio inpainting paper (EUSIPCO 2025)
- ITU-T P.862 (PESQ standard)
- TorchMetrics audio module
- mir_eval library

Metrics implemented:
- SNR (Signal-to-Noise Ratio)
- SI-SDR (Scale-Invariant Signal-to-Distortion Ratio)
- RMSE (Root Mean Squared Error)
- LSD (Log Spectral Distance)
- Spectral Convergence
"""

from dataclasses import dataclass
from typing import Dict

import numpy as np
from scipy.signal import stft


@dataclass
class MetricResult:
    """Result of a single metric computation."""

    value: float
    unit: str
    direction: str  # "higher_better" or "lower_better"
    quality: str  # "excellent", "good", "acceptable", "poor"


def snr(clean: np.ndarray, reconstructed: np.ndarray) -> float:
    """
    Calculate Signal-to-Noise Ratio in dB.

    Formula: SNR(dB) = 10 × log₁₀(P_signal / P_noise)
    where noise = clean - reconstructed

    Args:
        clean: Original undistorted audio (reference)
        reconstructed: Audio after click removal (estimated)

    Returns:
        SNR in dB (higher is better)

    Interpretation:
        > 30 dB: Excellent
        20-30 dB: Good
        10-20 dB: Acceptable
        < 10 dB: Poor
    """
    # Ensure same length
    min_len = min(len(clean), len(reconstructed))
    clean = clean[:min_len].astype(np.float64)
    recon = reconstructed[:min_len].astype(np.float64)

    # Signal power
    signal_power = np.sum(clean**2)

    # Noise power (difference)
    noise = clean - recon
    noise_power = np.sum(noise**2)

    # Avoid division by zero
    if noise_power < 1e-10:
        return np.inf

    return 10 * np.log10(signal_power / (noise_power + 1e-10))


def si_sdr(
    clean: np.ndarray, reconstructed: np.ndarray, zero_mean: bool = True
) -> float:
    """
    Calculate Scale-Invariant Signal-to-Distortion Ratio.

    Formula:
        α = <s', s> / ||s||²
        s_target = α × s
        e_noise = s' - s_target
        SI-SDR(dB) = 10 × log₁₀(||s_target||² / ||e_noise||²)

    Removes arbitrary scaling between signals by computing optimal projection.
    More robust than SNR for comparing algorithms with different gain characteristics.
    Used as primary metric in Janssen 2.0 audio inpainting paper.

    Args:
        clean: Original audio (reference, s)
        reconstructed: Processed audio (estimate, s')
        zero_mean: If True, remove DC component from both signals

    Returns:
        SI-SDR in dB (higher is better, can be negative)

    Interpretation:
        > 20 dB: Excellent
        10-20 dB: Good
        0-10 dB: Acceptable
        < 0 dB: Poor (reconstruction worse than silence)
    """
    eps = 1e-8

    # Ensure same length
    min_len = min(len(clean), len(reconstructed))
    clean = clean[:min_len].astype(np.float64)
    recon = reconstructed[:min_len].astype(np.float64)

    # Remove DC offset if requested
    if zero_mean:
        clean = clean - np.mean(clean)
        recon = recon - np.mean(recon)

    # Compute optimal scaling factor: α = <s', s> / ||s||²
    alpha = np.dot(recon, clean) / (np.dot(clean, clean) + eps)

    # Target signal (scaled reference)
    s_target = alpha * clean

    # Noise (residual error)
    e_noise = recon - s_target

    # SI-SDR in dB
    target_power = np.sum(s_target**2)
    noise_power = np.sum(e_noise**2)

    return 10 * np.log10((target_power + eps) / (noise_power + eps))


def rmse(clean: np.ndarray, reconstructed: np.ndarray) -> float:
    """
    Calculate Root Mean Squared Error in time domain.

    Formula: RMSE = √(1/N × Σᵢ(clean[i] - reconstructed[i])²)

    Args:
        clean: Original audio
        reconstructed: Processed audio

    Returns:
        RMSE value (lower is better, ≥ 0)
    """
    min_len = min(len(clean), len(reconstructed))
    clean = clean[:min_len].astype(np.float64)
    recon = reconstructed[:min_len].astype(np.float64)

    mse = np.mean((clean - recon) ** 2)
    return np.sqrt(mse)


def normalized_rmse(clean: np.ndarray, reconstructed: np.ndarray) -> float:
    """
    RMSE normalized by signal RMS (more interpretable across different signals).

    Formula: NRMSE = RMSE / RMS(clean)

    Args:
        clean: Original audio
        reconstructed: Processed audio

    Returns:
        Normalized RMSE (lower is better, dimensionless)

    Interpretation:
        < 0.05: Excellent
        0.05-0.1: Good
        0.1-0.2: Acceptable
        > 0.2: Poor
    """
    rmse_val = rmse(clean, reconstructed)
    signal_rms = np.sqrt(np.mean(clean.astype(np.float64) ** 2))
    return rmse_val / (signal_rms + 1e-10)


def log_spectral_distance(
    clean: np.ndarray,
    reconstructed: np.ndarray,
    sample_rate: int = 48000,
    n_fft: int = 2048,
    hop_length: int = 512,
) -> float:
    """
    Calculate Log Spectral Distance between two signals.

    Formula: LSD = √[(1/K) × Σₖ (10×log₁₀(|X[k]|²) - 10×log₁₀(|Y[k]|²))²]

    Measures spectral similarity in dB scale. More perceptually relevant
    than time-domain metrics. Used in Janssen 2.0 paper.

    Args:
        clean: Original audio
        reconstructed: Processed audio
        sample_rate: Sampling rate in Hz
        n_fft: FFT size
        hop_length: STFT hop length

    Returns:
        LSD in dB (lower is better)

    Interpretation:
        < 1.0 dB: Excellent
        1.0-2.0 dB: Good
        2.0-3.0 dB: Acceptable
        > 3.0 dB: Poor
    """
    eps = 1e-10

    # Ensure same length
    min_len = min(len(clean), len(reconstructed))
    clean = clean[:min_len].astype(np.float64)
    recon = reconstructed[:min_len].astype(np.float64)

    # Compute STFT
    _, _, Zxx_clean = stft(
        clean, fs=sample_rate, nperseg=n_fft, noverlap=n_fft - hop_length
    )
    _, _, Zxx_recon = stft(
        recon, fs=sample_rate, nperseg=n_fft, noverlap=n_fft - hop_length
    )

    # Power spectrograms
    power_clean = np.abs(Zxx_clean) ** 2 + eps
    power_recon = np.abs(Zxx_recon) ** 2 + eps

    # Log spectral distance in dB
    log_diff = 10 * np.log10(power_clean) - 10 * np.log10(power_recon)

    # RMS over frequency and time
    lsd = np.sqrt(np.mean(log_diff**2))

    return lsd


def spectral_convergence(
    clean: np.ndarray,
    reconstructed: np.ndarray,
    sample_rate: int = 48000,
    n_fft: int = 2048,
    hop_length: int = 512,
) -> float:
    """
    Calculate Spectral Convergence metric.

    Formula: SC = ||mag(Y_clean) - mag(Y_recon)||_F / ||mag(Y_clean)||_F

    Scale-independent measure of spectral similarity using Frobenius norm.
    Used in neural vocoder evaluation (ParallelWaveGAN, MelGAN).

    Args:
        clean: Original audio
        reconstructed: Processed audio
        sample_rate: Sampling rate
        n_fft: FFT size
        hop_length: STFT hop length

    Returns:
        Spectral convergence (lower is better, 0 = perfect)

    Interpretation:
        < 0.1: Excellent
        0.1-0.2: Good
        0.2-0.4: Acceptable
        > 0.4: Poor
    """
    # Ensure same length
    min_len = min(len(clean), len(reconstructed))
    clean = clean[:min_len].astype(np.float64)
    recon = reconstructed[:min_len].astype(np.float64)

    # Compute STFT
    _, _, Zxx_clean = stft(
        clean, fs=sample_rate, nperseg=n_fft, noverlap=n_fft - hop_length
    )
    _, _, Zxx_recon = stft(
        recon, fs=sample_rate, nperseg=n_fft, noverlap=n_fft - hop_length
    )

    # Magnitude spectrograms
    mag_clean = np.abs(Zxx_clean)
    mag_recon = np.abs(Zxx_recon)

    # Frobenius norm ratio
    numerator = np.linalg.norm(mag_clean - mag_recon, ord="fro")
    denominator = np.linalg.norm(mag_clean, ord="fro") + 1e-10

    return float(numerator / denominator)


def evaluate_reconstruction(
    clean: np.ndarray,
    reconstructed: np.ndarray,
    sample_rate: int = 48000,
) -> Dict[str, float]:
    """
    Compute all metrics for audio reconstruction evaluation.

    Args:
        clean: Original clean audio (ground truth)
        reconstructed: Audio after click removal
        sample_rate: Sample rate in Hz

    Returns:
        Dictionary with all metric values
    """
    return {
        "snr_db": snr(clean, reconstructed),
        "si_sdr_db": si_sdr(clean, reconstructed),
        "rmse": rmse(clean, reconstructed),
        "nrmse": normalized_rmse(clean, reconstructed),
        "lsd_db": log_spectral_distance(clean, reconstructed, sample_rate),
        "spectral_convergence": spectral_convergence(clean, reconstructed, sample_rate),
    }


def interpret_metrics(metrics: Dict[str, float]) -> Dict[str, str]:
    """
    Interpret metric values as quality levels.

    Args:
        metrics: Dictionary from evaluate_reconstruction()

    Returns:
        Dictionary with quality interpretations
    """
    interpretations = {}

    # SNR
    snr_val = metrics.get("snr_db", 0)
    if snr_val > 30:
        interpretations["snr"] = "excellent"
    elif snr_val > 20:
        interpretations["snr"] = "good"
    elif snr_val > 10:
        interpretations["snr"] = "acceptable"
    else:
        interpretations["snr"] = "poor"

    # SI-SDR
    si_sdr_val = metrics.get("si_sdr_db", 0)
    if si_sdr_val > 20:
        interpretations["si_sdr"] = "excellent"
    elif si_sdr_val > 10:
        interpretations["si_sdr"] = "good"
    elif si_sdr_val > 0:
        interpretations["si_sdr"] = "acceptable"
    else:
        interpretations["si_sdr"] = "poor"

    # Normalized RMSE
    nrmse_val = metrics.get("nrmse", 1)
    if nrmse_val < 0.05:
        interpretations["nrmse"] = "excellent"
    elif nrmse_val < 0.1:
        interpretations["nrmse"] = "good"
    elif nrmse_val < 0.2:
        interpretations["nrmse"] = "acceptable"
    else:
        interpretations["nrmse"] = "poor"

    # LSD
    lsd_val = metrics.get("lsd_db", 10)
    if lsd_val < 1.0:
        interpretations["lsd"] = "excellent"
    elif lsd_val < 2.0:
        interpretations["lsd"] = "good"
    elif lsd_val < 3.0:
        interpretations["lsd"] = "acceptable"
    else:
        interpretations["lsd"] = "poor"

    # Spectral Convergence
    sc_val = metrics.get("spectral_convergence", 1)
    if sc_val < 0.1:
        interpretations["spectral_convergence"] = "excellent"
    elif sc_val < 0.2:
        interpretations["spectral_convergence"] = "good"
    elif sc_val < 0.4:
        interpretations["spectral_convergence"] = "acceptable"
    else:
        interpretations["spectral_convergence"] = "poor"

    return interpretations


def print_metrics(metrics: Dict[str, float], title: str = "Evaluation Results"):
    """
    Pretty-print evaluation metrics with quality interpretations.

    Args:
        metrics: Dictionary from evaluate_reconstruction()
        title: Title for the output
    """
    interpretations = interpret_metrics(metrics)
    quality_icons = {
        "excellent": "✅",
        "good": "✓ ",
        "acceptable": "⚠️",
        "poor": "❌",
    }

    print()
    print("=" * 60)
    print(f"  {title}")
    print("=" * 60)

    print("\n📊 TIME-DOMAIN METRICS:")
    icon = quality_icons.get(interpretations.get("snr", ""), "  ")
    print(
        f"  {icon} SNR:      {metrics['snr_db']:8.2f} dB  ({interpretations.get('snr', '')})"
    )

    icon = quality_icons.get(interpretations.get("si_sdr", ""), "  ")
    print(
        f"  {icon} SI-SDR:   {metrics['si_sdr_db']:8.2f} dB  ({interpretations.get('si_sdr', '')})"
    )

    print(f"     RMSE:     {metrics['rmse']:8.6f}")

    icon = quality_icons.get(interpretations.get("nrmse", ""), "  ")
    print(
        f"  {icon} NRMSE:    {metrics['nrmse']:8.4f}     ({interpretations.get('nrmse', '')})"
    )

    print("\n🎵 SPECTRAL METRICS:")
    icon = quality_icons.get(interpretations.get("lsd", ""), "  ")
    print(
        f"  {icon} LSD:      {metrics['lsd_db']:8.2f} dB  ({interpretations.get('lsd', '')})"
    )

    icon = quality_icons.get(interpretations.get("spectral_convergence", ""), "  ")
    print(
        f"  {icon} Spec.Conv:{metrics['spectral_convergence']:8.4f}     ({interpretations.get('spectral_convergence', '')})"
    )

    print()
    print("=" * 60)
    print()


def compute_composite_score(metrics: Dict[str, float]) -> float:
    """
    Compute a single composite score for optimization.

    Combines multiple metrics into a single value to optimize.
    Higher is better.

    The formula weights:
    - SI-SDR (primary, scale-invariant)
    - SNR (secondary)
    - Negative LSD (lower LSD is better)
    - Negative spectral convergence

    Args:
        metrics: Dictionary from evaluate_reconstruction()

    Returns:
        Composite score (higher is better)
    """
    w_si_sdr = 0.4
    w_snr = 0.2
    w_lsd = 0.25
    w_sc = 0.15

    si_sdr_norm = metrics["si_sdr_db"] / 20.0
    snr_norm = metrics["snr_db"] / 30.0
    lsd_norm = -metrics["lsd_db"] / 5.0
    sc_norm = -metrics["spectral_convergence"] / 0.5

    composite = (
        w_si_sdr * si_sdr_norm + w_snr * snr_norm + w_lsd * lsd_norm + w_sc * sc_norm
    )

    return composite


def click_residual_energy(
    original: np.ndarray,
    processed: np.ndarray,
    sample_rate: int,
    beat_positions: np.ndarray,
    beep_duration_ms: float,
) -> float:
    """
    Measure click removal effectiveness by comparing energy at beat positions.

    Computes ratio of energy reduction at click locations.
    Higher value = better removal.

    Args:
        original: Audio with clicks
        processed: Audio after click removal
        sample_rate: Sample rate in Hz
        beat_positions: Beat positions in samples
        beep_duration_ms: Duration of clicks in ms

    Returns:
        Energy reduction ratio in dB (higher = better removal)
    """
    beep_samples = int(beep_duration_ms * sample_rate / 1000)
    eps = 1e-10

    original_energy = 0.0
    processed_energy = 0.0

    for pos in beat_positions:
        start = int(pos)
        end = min(start + beep_samples, len(original))
        if end <= start:
            continue

        original_energy += np.sum(original[start:end] ** 2)
        processed_energy += np.sum(processed[start:end] ** 2)

    if original_energy < eps:
        return 0.0

    reduction_ratio = original_energy / (processed_energy + eps)
    return 10 * np.log10(reduction_ratio + eps)


def boundary_smoothness(
    processed: np.ndarray,
    sample_rate: int,
    beat_positions: np.ndarray,
    beep_duration_ms: float,
    context_ms: float = 20.0,
) -> float:
    """
    Measure waveform continuity at reconstruction boundaries.

    Computes average discontinuity at the start/end of processed regions.
    Lower value = smoother transitions.

    Args:
        processed: Processed audio
        sample_rate: Sample rate
        beat_positions: Beat positions in samples
        beep_duration_ms: Beep duration in ms
        context_ms: Context window for smoothness check

    Returns:
        Average boundary discontinuity (lower = better)
    """
    beep_samples = int(beep_duration_ms * sample_rate / 1000)
    context_samples = int(context_ms * sample_rate / 1000)

    discontinuities = []

    for pos in beat_positions:
        start = int(pos)
        end = min(start + beep_samples, len(processed))

        if start < context_samples or end + context_samples > len(processed):
            continue

        pre_context = processed[start - context_samples : start]
        post_context = processed[end : end + context_samples]
        region = processed[start:end]

        if len(pre_context) == 0 or len(post_context) == 0 or len(region) == 0:
            continue

        pre_slope = np.mean(np.diff(pre_context[-10:])) if len(pre_context) >= 10 else 0
        region_start_slope = np.mean(np.diff(region[:10])) if len(region) >= 10 else 0
        start_discontinuity = abs(region[0] - pre_context[-1]) + abs(
            region_start_slope - pre_slope
        )

        post_slope = (
            np.mean(np.diff(post_context[:10])) if len(post_context) >= 10 else 0
        )
        region_end_slope = np.mean(np.diff(region[-10:])) if len(region) >= 10 else 0
        end_discontinuity = abs(post_context[0] - region[-1]) + abs(
            post_slope - region_end_slope
        )

        discontinuities.append(start_discontinuity + end_discontinuity)

    if not discontinuities:
        return 0.0

    return float(np.mean(discontinuities))


def spectral_smoothness_at_boundaries(
    processed: np.ndarray,
    sample_rate: int,
    beat_positions: np.ndarray,
    beep_duration_ms: float,
    n_fft: int = 512,
) -> float:
    """
    Measure spectral continuity at reconstruction boundaries.

    Compares spectra just before and just after processed regions.
    Lower value = more natural spectral transitions.

    Args:
        processed: Processed audio
        sample_rate: Sample rate
        beat_positions: Beat positions
        beep_duration_ms: Beep duration
        n_fft: FFT size for spectral analysis

    Returns:
        Average spectral discontinuity (lower = better)
    """
    beep_samples = int(beep_duration_ms * sample_rate / 1000)
    half_fft = n_fft // 2

    spectral_diffs = []

    for pos in beat_positions:
        start = int(pos)
        end = min(start + beep_samples, len(processed))

        if start < n_fft or end + n_fft > len(processed):
            continue

        pre_spectrum = np.abs(np.fft.rfft(processed[start - n_fft : start]))
        post_spectrum = np.abs(np.fft.rfft(processed[end : end + n_fft]))

        pre_spectrum = pre_spectrum / (np.sum(pre_spectrum) + 1e-10)
        post_spectrum = post_spectrum / (np.sum(post_spectrum) + 1e-10)

        spectral_diff = np.sqrt(np.mean((pre_spectrum - post_spectrum) ** 2))
        spectral_diffs.append(spectral_diff)

    if not spectral_diffs:
        return 0.0

    return float(np.mean(spectral_diffs))


def energy_consistency(
    original: np.ndarray,
    processed: np.ndarray,
    sample_rate: int,
    beat_positions: np.ndarray,
    beep_duration_ms: float,
    context_ms: float = 50.0,
) -> float:
    """
    Check that energy in processed regions matches surrounding context.

    Detects artificial dips or spikes from poor reconstruction.
    Value closer to 1.0 = more natural energy profile.

    Args:
        original: Original audio with clicks
        processed: Processed audio
        sample_rate: Sample rate
        beat_positions: Beat positions
        beep_duration_ms: Beep duration
        context_ms: Context window

    Returns:
        Energy consistency ratio (closer to 1.0 = better)
    """
    beep_samples = int(beep_duration_ms * sample_rate / 1000)
    context_samples = int(context_ms * sample_rate / 1000)

    ratios = []

    for pos in beat_positions:
        start = int(pos)
        end = min(start + beep_samples, len(processed))

        if start < context_samples or end + context_samples > len(processed):
            continue

        pre_energy = np.mean(processed[start - context_samples : start] ** 2)
        post_energy = np.mean(processed[end : end + context_samples] ** 2)
        context_energy = (pre_energy + post_energy) / 2

        region_energy = np.mean(processed[start:end] ** 2)

        if context_energy > 1e-10:
            ratio = region_energy / context_energy
            ratios.append(ratio)

    if not ratios:
        return 1.0

    mean_ratio = np.mean(ratios)
    return float(mean_ratio)


def evaluate_blind(
    original: np.ndarray,
    processed: np.ndarray,
    sample_rate: int,
    beat_positions: np.ndarray,
    beep_duration_ms: float,
) -> Dict[str, float]:
    """
    Evaluate click removal quality without clean reference.

    Args:
        original: Audio with clicks (input)
        processed: Audio after click removal (output)
        sample_rate: Sample rate
        beat_positions: Known beat positions
        beep_duration_ms: Beep duration

    Returns:
        Dictionary of blind quality metrics
    """
    return {
        "click_reduction_db": click_residual_energy(
            original, processed, sample_rate, beat_positions, beep_duration_ms
        ),
        "boundary_smoothness": boundary_smoothness(
            processed, sample_rate, beat_positions, beep_duration_ms
        ),
        "spectral_smoothness": spectral_smoothness_at_boundaries(
            processed, sample_rate, beat_positions, beep_duration_ms
        ),
        "energy_consistency": energy_consistency(
            original, processed, sample_rate, beat_positions, beep_duration_ms
        ),
    }


def compute_blind_score(metrics: Dict[str, float]) -> float:
    """
    Compute composite score from blind metrics.

    Higher is better.

    Args:
        metrics: Dictionary from evaluate_blind()

    Returns:
        Composite blind quality score
    """
    click_reduction = metrics["click_reduction_db"]
    boundary = metrics["boundary_smoothness"]
    spectral = metrics["spectral_smoothness"]
    energy = metrics["energy_consistency"]

    click_score = min(click_reduction / 20.0, 1.0)

    boundary_score = max(0, 1.0 - boundary * 100)
    spectral_score = max(0, 1.0 - spectral * 10)

    energy_deviation = abs(1.0 - energy)
    energy_score = max(0, 1.0 - energy_deviation * 2)

    w_click = 0.5
    w_boundary = 0.15
    w_spectral = 0.20
    w_energy = 0.15

    composite = (
        w_click * click_score
        + w_boundary * boundary_score
        + w_spectral * spectral_score
        + w_energy * energy_score
    )

    return composite


def print_blind_metrics(
    metrics: Dict[str, float], title: str = "Blind Quality Metrics"
):
    """Pretty-print blind evaluation metrics."""
    print()
    print("=" * 60)
    print(f"  {title}")
    print("=" * 60)

    click_db = metrics["click_reduction_db"]
    if click_db > 15:
        quality = "excellent"
        icon = "✅"
    elif click_db > 10:
        quality = "good"
        icon = "✓ "
    elif click_db > 5:
        quality = "acceptable"
        icon = "⚠️"
    else:
        quality = "poor"
        icon = "❌"
    print(f"\n🎯 CLICK REMOVAL:")
    print(f"  {icon} Reduction: {click_db:8.2f} dB  ({quality})")

    boundary = metrics["boundary_smoothness"]
    if boundary < 0.005:
        quality = "excellent"
        icon = "✅"
    elif boundary < 0.01:
        quality = "good"
        icon = "✓ "
    elif boundary < 0.02:
        quality = "acceptable"
        icon = "⚠️"
    else:
        quality = "poor"
        icon = "❌"
    print(f"\n🔗 BOUNDARY QUALITY:")
    print(f"  {icon} Smoothness: {boundary:8.6f}  ({quality})")

    spectral = metrics["spectral_smoothness"]
    if spectral < 0.05:
        quality = "excellent"
        icon = "✅"
    elif spectral < 0.1:
        quality = "good"
        icon = "✓ "
    elif spectral < 0.2:
        quality = "acceptable"
        icon = "⚠️"
    else:
        quality = "poor"
        icon = "❌"
    print(f"  {icon} Spectral:   {spectral:8.6f}  ({quality})")

    energy = metrics["energy_consistency"]
    deviation = abs(1.0 - energy)
    if deviation < 0.1:
        quality = "excellent"
        icon = "✅"
    elif deviation < 0.2:
        quality = "good"
        icon = "✓ "
    elif deviation < 0.4:
        quality = "acceptable"
        icon = "⚠️"
    else:
        quality = "poor"
        icon = "❌"
    print(f"\n⚡ ENERGY PROFILE:")
    print(f"  {icon} Consistency: {energy:8.4f}  ({quality})")

    score = compute_blind_score(metrics)
    print(f"\n📊 COMPOSITE SCORE: {score:.4f}")
    print()
    print("=" * 60)
    print()


if __name__ == "__main__":
    # Example usage / test
    print("Audio Quality Metrics Module")
    print("=" * 40)

    # Create test signals
    np.random.seed(42)
    sample_rate = 48000
    duration = 1.0
    t = np.linspace(0, duration, int(sample_rate * duration))

    # Clean signal: 440 Hz sine wave
    clean_signal = np.sin(2 * np.pi * 440 * t)

    # Reconstructed with slight noise
    noise_level = 0.01
    reconstructed_signal = (
        clean_signal + np.random.randn(len(clean_signal)) * noise_level
    )

    # Compute metrics
    metrics = evaluate_reconstruction(clean_signal, reconstructed_signal, sample_rate)
    print_metrics(metrics, "Test: Sine wave with small noise")

    # Test with worse reconstruction
    noise_level = 0.1
    reconstructed_noisy = (
        clean_signal + np.random.randn(len(clean_signal)) * noise_level
    )
    metrics_noisy = evaluate_reconstruction(
        clean_signal, reconstructed_noisy, sample_rate
    )
    print_metrics(metrics_noisy, "Test: Sine wave with larger noise")

    # Composite scores
    print(f"Composite score (good): {compute_composite_score(metrics):.4f}")
    print(f"Composite score (noisy): {compute_composite_score(metrics_noisy):.4f}")
