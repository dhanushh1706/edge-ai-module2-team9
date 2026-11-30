"""audio_utils.py -- Quantisation, packing, SQNR, and NumPy log-mel/MFCC pipeline.
Team 9: OPTIMA
Matches doorbell_board_starter.ino and features.h exactly.
"""
import numpy as np

FMT_INFO = {
    "f32": {"bits": 32, "bytes": 4, "qmax": 1.0,     "dtype": np.dtype("<f4")},
    "i16": {"bits": 16, "bytes": 2, "qmax": 32767.0, "dtype": np.dtype("<i2")},
    "i8":  {"bits": 8,  "bytes": 1, "qmax": 127.0,   "dtype": np.dtype("i1")},
}


def quantise(x: np.ndarray, fmt: str = "i16", scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Quantise float32 signal x into integer codes q and dequantised float32 xhat."""
    x = np.asarray(x, dtype=np.float32)
    if fmt == "f32":
        return x.astype("<f4"), x.astype(np.float32)
    if fmt == "i16":
        q = np.clip(np.round(x / scale * 32767.0), -32768, 32767).astype("<i2")
        xhat = (q.astype(np.float32) / 32767.0) * scale
        return q, xhat
    if fmt == "i8":
        q = np.clip(np.round(x / scale * 127.0), -128, 127).astype(np.int8)
        xhat = (q.astype(np.float32) / 127.0) * scale
        return q, xhat
    raise ValueError(f"Unsupported fmt: {fmt}")


def pack(x: np.ndarray, fmt: str = "i16", scale: float = 1.0) -> bytes:
    """Quantise and pack samples to little-endian wire bytes."""
    q, _ = quantise(x, fmt=fmt, scale=scale)
    return q.tobytes()


def unpack(payload: bytes, fmt: str = "i16", scale: float = 1.0) -> np.ndarray:
    """Unpack wire bytes into dequantised float32 samples (identical to board pushSamples)."""
    info = FMT_INFO[fmt]
    arr = np.frombuffer(payload, dtype=info["dtype"])
    if fmt == "f32":
        return arr.astype(np.float32)
    return (arr.astype(np.float32) / info["qmax"]) * scale


def sqnr_db(x: np.ndarray, xhat: np.ndarray) -> float:
    """Signal-to-quantisation-noise ratio in dB: 10*log10(P_signal / P_error)."""
    x = np.asarray(x, dtype=np.float64)
    err = x - np.asarray(xhat, dtype=np.float64)
    p_sig = np.mean(x ** 2)
    p_err = np.mean(err ** 2)
    if p_err == 0.0:
        return float("inf")
    return float(10.0 * np.log10(max(p_sig, 1e-30) / p_err))


def mel_filterbank(fs: int, nfft: int, mels: int = 40) -> np.ndarray:
    """HTK mel triangles from 20 Hz to fs/2 matching features.h."""
    nb = nfft // 2 + 1
    hz2mel = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)
    mel2hz = lambda m: 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    m0, m1 = hz2mel(20.0), hz2mel(fs / 2.0)
    edges = mel2hz(np.linspace(m0, m1, mels + 2))
    freqs = np.arange(nb, dtype=np.float64) * fs / nfft
    W = np.zeros((mels, nb), dtype=np.float64)
    for m in range(mels):
        lo, ce, hi = edges[m], edges[m + 1], edges[m + 2]
        up = (freqs > lo) & (freqs <= ce)
        dn = (freqs > ce) & (freqs < hi)
        W[m, up] = (freqs[up] - lo) / (ce - lo)
        W[m, dn] = (hi - freqs[dn]) / (hi - ce)
    return W.astype(np.float32)


def dct_matrix(mels: int, mfcc: int) -> np.ndarray:
    """Orthonormal DCT-II matrix of shape (mfcc, mels) matching features.h."""
    q = np.arange(mfcc, dtype=np.float64)[:, None]
    m = np.arange(mels, dtype=np.float64)[None, :]
    scale = np.where(q == 0, np.sqrt(1.0 / mels), np.sqrt(2.0 / mels))
    return (scale * np.cos(np.pi * q * (2.0 * m + 1.0) / (2.0 * mels))).astype(np.float32)


def features(x: np.ndarray, fs: int = 16000, win: int = 480, hop: int = 320,
             nfft: int = 512, mels: int = 40, mfcc: int = 0) -> np.ndarray:
    """Compute log-mel (or MFCC) features in NumPy matching features.h."""
    x = np.asarray(x, dtype=np.float32)
    if x.size < win:
        dim = mfcc if mfcc else mels
        return np.zeros((0, dim), dtype=np.float32)
    n_frames = 1 + (x.size - win) // hop
    idx = np.arange(win)[None, :] + np.arange(n_frames)[:, None] * hop
    frames = x[idx] * np.hanning(win).astype(np.float32)[None, :]
    spec = np.fft.rfft(frames, n=nfft, axis=1)
    power = ((spec.real ** 2 + spec.imag ** 2) / nfft).astype(np.float32)
    W = mel_filterbank(fs, nfft, mels)
    mel_e = power @ W.T
    log_mel = (10.0 * np.log10(np.maximum(mel_e, 1e-10))).astype(np.float32)
    if mfcc:
        D = dct_matrix(mels, mfcc)
        return (log_mel @ D.T).astype(np.float32)
    return log_mel
