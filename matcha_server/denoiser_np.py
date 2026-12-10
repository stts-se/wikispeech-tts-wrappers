"""Numpy version of Matcha's vocoder bias denoiser (matcha/hifigan/denoiser.py), for ONNX
models with the vocoder in the graph, where the PyTorch denoiser can't be used.

The denoiser removes the vocoder's constant background noise: the noise spectrum ("bias") is
the vocoder's output for a silent (all-zero) mel spectrogram, computed once from the vocoder
and saved as <model>.denoiser.npy by matcha.onnx.export (or make_denoiser_bias.py). Each
synthesised waveform is converted to a spectrogram, bias * strength is subtracted from the
magnitudes (clamped at 0), and the result is converted back with the original phases.

The STFT/inverse STFT match torch.stft/torch.istft as used by the PyTorch denoiser:
n_fft = win_length = 1024, hop = 256, periodic Hann window, center=True, reflect padding.
"""

import numpy as np

N_FFT = 1024
HOP = 256
WINDOW = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)).astype(np.float64)  # periodic Hann, like torch.hann_window


def load_bias(path):
    """Bias magnitude spectrum, shape (N_FFT // 2 + 1,)"""
    bias = np.load(path).astype(np.float64).reshape(-1)
    if bias.shape[0] != N_FFT // 2 + 1:
        raise ValueError(f"Denoiser bias in {path} has {bias.shape[0]} values, expected {N_FFT // 2 + 1}")
    return bias


def _stft(x):
    pad = N_FFT // 2
    xp = np.pad(x, pad, mode="reflect")
    n_frames = 1 + (len(xp) - N_FFT) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n_frames)[:, None]
    return np.fft.rfft(xp[idx] * WINDOW, axis=1)  # (frames, freqs)


def _istft(spec):
    n_frames = spec.shape[0]
    frames = np.fft.irfft(spec, n=N_FFT, axis=1) * WINDOW
    out_len = N_FFT + HOP * (n_frames - 1)
    y = np.zeros(out_len)
    wsum = np.zeros(out_len)
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n_frames)[:, None]
    np.add.at(y, idx, frames)
    np.add.at(wsum, idx, np.broadcast_to(WINDOW ** 2, frames.shape))
    y /= np.where(wsum > 1e-11, wsum, 1.0)
    start = N_FFT // 2
    return y[start:start + HOP * (n_frames - 1)]  # same length as torch.istft(center=True)


def denoise(audio, bias, strength):
    """audio: 1-D float waveform; bias: from load_bias; strength: denoiser_strength (e.g. 0.00025).
    Returns a float32 waveform (length rounded down to a multiple of 256, like the PyTorch denoiser)."""
    if len(audio) < N_FFT // 2 + 1:
        return np.asarray(audio, dtype=np.float32)  # too short for reflect padding; nothing to denoise
    spec = _stft(np.asarray(audio, dtype=np.float64))
    mag = np.abs(spec)
    phase = np.angle(spec)
    mag = np.maximum(mag - bias[None, :] * strength, 0.0)
    return _istft(mag * np.exp(1j * phase)).astype(np.float32)
