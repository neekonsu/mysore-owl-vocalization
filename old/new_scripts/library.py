from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from scipy.signal import butter, find_peaks, sosfiltfilt, stft
from sklearn.cluster import AgglomerativeClustering, KMeans, SpectralClustering
from sklearn.metrics import pairwise_distances
from sklearn.manifold import TSNE
from tqdm import tqdm


@dataclass
class Config:
    sample_rate: int = 48_000
    bandpass_hz: Tuple[int, int] = (2_000, 8_000)
    chunk_sec: int = 7200
    rms_win_ms: int = 25
    rms_hop_ms: int = 5
    min_seg_ms: int = 75
    merge_gap_ms: int = 75
    n_fft: int = 1024
    hop_fft: int = 512
    ref_db_floor: float = 1e-12
    sigma_mult_hi: float = 3.0
    sigma_mult_lo: float = 3.0
    hangover_ms: int = 30
    preroll_ms: int = 30


def iter_audio_chunks(path: Path, cfg: Config, show_pbar: bool = True):
    sr = cfg.sample_rate
    frames_per_chunk = cfg.chunk_sec * sr
    with sf.SoundFile(path) as snd:
        if snd.samplerate != sr:
            raise ValueError(f"Expected {sr} Hz but file is {snd.samplerate} Hz")

        total_chunks = int(np.ceil(snd.frames / frames_per_chunk))
        pbar = tqdm(total=total_chunks, desc="Streaming audio", unit="chunk") if show_pbar else None
        idx = 0
        try:
            while True:
                data = snd.read(frames_per_chunk, dtype="float32", always_2d=True)
                if data.size == 0:
                    break
                y = data.mean(axis=1)
                yield y, idx
                idx += len(y)
                if pbar:
                    pbar.update(1)
        finally:
            if pbar:
                pbar.close()


def bandpass(y: np.ndarray, sr: int, low: float, high: float, order: int = 4) -> np.ndarray:
    sos = butter(order, [low, high], btype="bandpass", fs=sr, output="sos")
    return sosfiltfilt(sos, y)


def rms_envelope(y: np.ndarray, sr: int, win_samp: int, hop_samp: int) -> np.ndarray:
    del sr
    pad = (-len(y)) % hop_samp
    if pad:
        y = np.pad(y, (0, pad), mode="constant")

    y_frames = y.reshape(-1, hop_samp)
    frame_energy = np.square(y_frames).mean(axis=1)
    win = np.ones(max(1, win_samp // hop_samp), dtype=np.float32)
    return np.sqrt(np.convolve(frame_energy, win, "same"))


def detect_segments(
    y: np.ndarray,
    sr: int,
    cfg: Config,
    progress: bool = False,
    chunk_offset: int = 0,
    do_bandpass: bool = True,
) -> List[Tuple[int, int]]:
    if do_bandpass:
        y = bandpass(y, sr, *cfg.bandpass_hz)

    hop = int(cfg.rms_hop_ms * 1e-3 * sr)
    win = int(cfg.rms_win_ms * 1e-3 * sr)
    env = rms_envelope(y, sr, win, hop)
    power_env = np.square(env)

    peaks, _ = find_peaks(
        power_env,
        height=np.percentile(power_env, 80),
        distance=int(cfg.min_seg_ms / cfg.rms_hop_ms),
    )

    baseline_pool = []
    for a, b in zip(peaks[:-1], peaks[1:]):
        slice_ = power_env[a:b]
        baseline_pool.extend(slice_[slice_ < np.median(slice_)])
    if not baseline_pool:
        baseline_pool = power_env

    mu = float(np.mean(baseline_pool))
    sig = float(np.std(baseline_pool, ddof=0))
    th_hi = mu + cfg.sigma_mult_hi * sig
    th_lo = mu + cfg.sigma_mult_lo * sig
    active_hi = power_env >= th_hi
    active_lo = power_env >= th_lo

    iterable = tqdm(range(len(power_env)), desc="Detect segments", leave=False, unit="frame") if progress else range(len(power_env))
    segs = []
    in_seg = False
    start_f = 0
    hang = 0
    hang_frames = int(cfg.hangover_ms / cfg.rms_hop_ms)

    for i in iterable:
        if not in_seg:
            if active_hi[i]:
                in_seg = True
                start_f = i
                hang = 0
        elif active_lo[i]:
            hang = 0
        else:
            hang += 1
            if hang >= hang_frames:
                end_f = i - hang_frames
                segs.append((start_f, max(end_f, start_f + 1)))
                in_seg = False

    if in_seg:
        segs.append((start_f, len(power_env) - 1))

    merged: List[List[int]] = []
    gap_frames = int(cfg.merge_gap_ms / cfg.rms_hop_ms)
    min_frames = int(cfg.min_seg_ms / cfg.rms_hop_ms)
    for s, e in segs:
        if (e - s) < min_frames:
            continue
        if not merged or s - merged[-1][1] > gap_frames:
            merged.append([s, e])
        else:
            merged[-1][1] = e

    preroll = int(cfg.preroll_ms * 1e-3 * sr)
    hang_s = int(cfg.hangover_ms * 1e-3 * sr)
    chunk_end = chunk_offset + len(y)
    out = []
    for s_f, e_f in merged:
        start = max(chunk_offset, chunk_offset + s_f * hop - preroll)
        end = min(chunk_end, chunk_offset + e_f * hop + hang_s)
        if end > start:
            out.append((start, end))
    return out


def segment_spectro_db(y_seg: np.ndarray, sr: int, cfg: Config) -> np.ndarray:
    _, _, Z = stft(
        y_seg,
        fs=sr,
        nperseg=cfg.n_fft,
        noverlap=cfg.n_fft - cfg.hop_fft,
        window="hann",
        padded=False,
        boundary=None,
    )
    power = np.square(np.abs(Z), dtype=np.float32)
    avg_pow = power.mean(axis=1)
    return (10.0 * np.log10(avg_pow + cfg.ref_db_floor)).astype(np.float32)


def compute_segment_durations(segs: List[Tuple[int, int]], sr: int, unit: str = "ms") -> np.ndarray:
    if len(segs) == 0:
        return np.array([], dtype=np.float32)
    dur_s = np.array([e - s for (s, e) in segs], dtype=np.float64) / float(sr)
    if unit == "s":
        return dur_s.astype(np.float32)
    if unit == "ms":
        return (dur_s * 1000.0).astype(np.float32)
    raise ValueError("unit must be 's' or 'ms'")


def plot_duration_histogram(
    durations: np.ndarray,
    bins: int | str = "auto",
    unit: str = "ms",
    log_x: bool = False,
    show: bool = True,
    save_path: Optional[Path] = None,
    title: Optional[str] = None,
) -> Optional[Path]:
    if len(durations) == 0:
        raise ValueError("No durations to plot.")

    med = float(np.median(durations))
    mean = float(np.mean(durations))
    plt.figure(figsize=(8, 3))
    plt.hist(durations, bins=bins, edgecolor="none")
    plt.axvline(med, linestyle="--", linewidth=1.2, label=f"median = {med:.1f} {unit}")
    plt.axvline(mean, linestyle=":", linewidth=1.2, label=f"mean = {mean:.1f} {unit}")
    if log_x:
        plt.xscale("log")
    plt.xlabel(f"Duration ({unit})")
    plt.ylabel("Count")
    plt.title(title or f"Call duration distribution (N={len(durations)})")
    plt.legend(frameon=False)
    plt.tight_layout()

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150)
    if show:
        plt.show()
    plt.close()
    return save_path


def concat_calls_sorted_by_duration(
    audio_path: Path,
    sr: int,
    segs: List[Tuple[int, int]],
    out_wav: Path,
    gap_ms: int = 100,
    limit: Optional[int] = None,
) -> Path:
    if len(segs) == 0:
        raise ValueError("No segments provided.")

    durations = np.array([e - s for (s, e) in segs], dtype=np.int64)
    order = np.argsort(durations, kind="stable")
    if limit is not None:
        order = order[: int(limit)]

    gap_len = int(round(gap_ms * 1e-3 * sr))
    gap = np.zeros(gap_len, dtype=np.float32) if gap_len > 0 else None
    out_wav.parent.mkdir(parents=True, exist_ok=True)

    with sf.SoundFile(audio_path) as snd, sf.SoundFile(out_wav, mode="w", samplerate=sr, channels=1, subtype="PCM_16") as out, tqdm(
        total=len(order), desc=f"Concat -> {out_wav.name}", unit="call"
    ) as bar:
        if snd.samplerate != sr:
            raise ValueError(f"Expected {sr} Hz but file has {snd.samplerate} Hz")
        for idx in order:
            s, e = segs[int(idx)]
            if e > s:
                snd.seek(s)
                clip = snd.read(e - s, dtype="float32", always_2d=True).mean(axis=1)
                out.write(np.asarray(clip, order="C"))
                if gap is not None and len(gap) > 0:
                    out.write(gap)
            bar.update(1)
    return out_wav


def hz_to_mel(hz: float) -> float:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def mel_to_hz(mel: float) -> float:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def mel_filterbank(sr: int, n_fft: int, n_mels: int = 40, fmin: float = 0.0, fmax: Optional[float] = None) -> np.ndarray:
    if fmax is None:
        fmax = sr / 2.0
    fmin = max(0.0, float(fmin))
    fmax = min(sr / 2.0, float(fmax))
    if fmax <= fmin:
        raise ValueError(f"fmax must be > fmin (got fmin={fmin}, fmax={fmax})")

    n_freq = n_fft // 2 + 1
    mel_points = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    hz_points = mel_to_hz(mel_points)
    bin_points = np.floor((n_fft + 1) * hz_points / sr).astype(int)
    bin_points = np.clip(bin_points, 0, n_freq - 1)

    fb = np.zeros((n_mels, n_freq), dtype=np.float32)
    for m in range(1, n_mels + 1):
        left = bin_points[m - 1]
        center = bin_points[m]
        right = bin_points[m + 1]
        if center == left:
            center = min(center + 1, n_freq - 1)
        if right == center:
            right = min(right + 1, n_freq - 1)
        if center > left:
            fb[m - 1, left:center] = (np.arange(left, center) - left) / (center - left)
        if right > center:
            fb[m - 1, center:right] = (right - np.arange(center, right)) / (right - center)
    return fb


def _frame_signal(y: np.ndarray, frame_length: int, hop_length: int) -> np.ndarray:
    if y.ndim != 1:
        raise ValueError("y must be mono (1D array).")
    if frame_length <= 0 or hop_length <= 0:
        raise ValueError("frame_length and hop_length must be positive.")

    n = y.shape[0]
    if n < frame_length:
        y = np.pad(y, (0, frame_length - n), mode="constant")
        n = y.shape[0]

    n_frames = 1 + (n - frame_length) // hop_length
    stride = y.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        y,
        shape=(n_frames, frame_length),
        strides=(hop_length * stride, stride),
        writeable=False,
    )
    return frames.copy()


def compute_mfcc(
    y: np.ndarray,
    sr: int,
    n_mfcc: int = 13,
    n_fft: int = 1024,
    hop_length: int = 256,
    win_length: Optional[int] = None,
    n_mels: int = 40,
    fmin: float = 0.0,
    fmax: Optional[float] = None,
    include_c0: bool = True,
    eps: float = 1e-10,
) -> np.ndarray:
    from scipy.fftpack import dct

    y = np.asarray(y, dtype=np.float32)
    if win_length is None:
        win_length = n_fft
    if win_length > n_fft:
        raise ValueError("win_length cannot exceed n_fft.")

    frames = _frame_signal(y, frame_length=win_length, hop_length=hop_length)
    frames *= np.hanning(win_length).astype(np.float32)[None, :]
    if win_length < n_fft:
        frames = np.pad(frames, ((0, 0), (0, n_fft - win_length)), mode="constant")

    spec = np.fft.rfft(frames, n=n_fft, axis=1)
    power = (np.abs(spec) ** 2).astype(np.float32)
    fb = mel_filterbank(sr=sr, n_fft=n_fft, n_mels=n_mels, fmin=fmin, fmax=fmax)
    log_mel = np.log(np.maximum(power @ fb.T, eps))
    cepstra = dct(log_mel, type=2, axis=1, norm="ortho")

    if include_c0:
        if n_mfcc > cepstra.shape[1]:
            raise ValueError("n_mfcc exceeds available cepstral dimension.")
        mfcc = cepstra[:, :n_mfcc]
    else:
        if n_mfcc + 1 > cepstra.shape[1]:
            raise ValueError("n_mfcc exceeds available cepstral dimension after dropping c0.")
        mfcc = cepstra[:, 1 : n_mfcc + 1]
    return mfcc.astype(np.float32)


def compute_delta(feat: np.ndarray, width: int = 2) -> np.ndarray:
    feat = np.asarray(feat, dtype=np.float32)
    if feat.ndim != 2:
        raise ValueError("feat must have shape (T, D).")
    if width <= 0:
        raise ValueError("width must be a positive integer.")

    T, D = feat.shape
    denom = 2.0 * sum(n * n for n in range(1, width + 1))
    padded = np.pad(feat, ((width, width), (0, 0)), mode="edge")
    delta = np.zeros((T, D), dtype=np.float32)
    for t in range(T):
        num = 0.0
        for n in range(1, width + 1):
            num += n * (padded[t + width + n] - padded[t + width - n])
        delta[t] = num / denom
    return delta


def compute_delta_delta(feat: np.ndarray, width: int = 2) -> np.ndarray:
    return compute_delta(compute_delta(feat, width=width), width=width).astype(np.float32)


def stack_mfcc_deltas(mfcc: np.ndarray, delta: np.ndarray, delta2: np.ndarray) -> np.ndarray:
    if mfcc.shape != delta.shape or mfcc.shape != delta2.shape:
        raise ValueError("mfcc, delta, and delta2 must have the same shape (T, M).")
    return np.concatenate([mfcc, delta, delta2], axis=1).astype(np.float32)


def dtw_distance(
    seq_a: np.ndarray,
    seq_b: np.ndarray,
    normalize: bool = True,
    window: Optional[int] = None,
    window_ratio: Optional[float] = None,
) -> float:
    seq_a = np.asarray(seq_a, dtype=np.float32)
    seq_b = np.asarray(seq_b, dtype=np.float32)
    T = int(seq_a.shape[0])
    U = int(seq_b.shape[0])
    if T == 0 or U == 0:
        return float("inf")

    if window is not None:
        w = int(window)
    elif window_ratio is not None:
        if not (0.0 < float(window_ratio) <= 1.0):
            raise ValueError("window_ratio must be in (0, 1].")
        w = int(np.ceil(float(window_ratio) * max(T, U)))
    else:
        w = max(T, U)

    w = min(max(w, abs(T - U)), max(T, U))
    prev = np.full((U + 1,), np.inf, dtype=np.float32)
    curr = np.full((U + 1,), np.inf, dtype=np.float32)
    prev[0] = np.float32(0.0)

    for i in range(1, T + 1):
        curr[:] = np.inf
        j0 = max(1, i - w)
        j1 = min(U, i + w)
        a = seq_a[i - 1]
        for j in range(j0, j1 + 1):
            diff = a - seq_b[j - 1]
            cost = np.sqrt(np.dot(diff, diff))
            curr[j] = cost + min(prev[j], curr[j - 1], prev[j - 1])
        prev, curr = curr, prev

    dist = float(prev[U])
    if normalize and np.isfinite(dist):
        dist /= float(T + U)
    return dist


def pairwise_dtw_distance_matrix(
    seqs: Sequence[np.ndarray],
    show_progress: bool = True,
    dtype: Any = np.float32,
    window: Optional[int] = None,
    window_ratio: Optional[float] = None,
) -> np.ndarray:
    N = len(seqs)
    Dmat = np.zeros((N, N), dtype=dtype)
    iterator = tqdm(range(N), total=N, desc="DTW rows") if show_progress else range(N)
    for i in iterator:
        for j in range(i + 1, N):
            d = dtw_distance(seqs[i], seqs[j], normalize=True, window=window, window_ratio=window_ratio)
            Dmat[i, j] = dtype(d)
            Dmat[j, i] = dtype(d)
    return Dmat


def distance_to_affinity_rbf(D: np.ndarray, sigma: Optional[float] = None, eps: float = 1e-12) -> np.ndarray:
    D = np.asarray(D, dtype=np.float32)
    if D.ndim != 2 or D.shape[0] != D.shape[1]:
        raise ValueError("D must be a square (N, N) matrix.")

    if sigma is None:
        tri = D[np.triu_indices(D.shape[0], k=1)]
        tri = tri[tri > 0]
        sigma = 1.0 if tri.size == 0 else float(np.median(tri))
    sigma = max(float(sigma), float(eps))
    A = np.exp(-(D * D) / (2.0 * sigma * sigma)).astype(np.float32)
    np.fill_diagonal(A, 1.0)
    return A


def hierarchical_cluster_from_distance(D: np.ndarray, k: int, linkage_method: str = "average") -> np.ndarray:
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    D = np.asarray(D, dtype=np.float32)
    if k <= 0:
        raise ValueError("k must be a positive integer.")
    if D.ndim != 2 or D.shape[0] != D.shape[1]:
        raise ValueError("D must be square (N, N).")

    Z = linkage(squareform(D, checks=False), method=linkage_method)
    return (fcluster(Z, t=int(k), criterion="maxclust").astype(np.int32) - 1)


def spectral_cluster_from_affinity(A: np.ndarray, k: int, random_state: int = 0) -> np.ndarray:
    A = np.asarray(A, dtype=np.float32)
    if k <= 0:
        raise ValueError("k must be a positive integer.")
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("A must be square (N, N).")

    model = SpectralClustering(
        n_clusters=int(k),
        affinity="precomputed",
        assign_labels="kmeans",
        random_state=int(random_state),
    )
    return model.fit_predict(A).astype(np.int32)


def hdbscan_cluster_from_distance(
    D: np.ndarray,
    min_cluster_size: int = 3,
    min_samples: Optional[int] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    D = np.asarray(D, dtype=np.float64, order="C")
    if D.ndim != 2 or D.shape[0] != D.shape[1]:
        raise ValueError("D must be square (N, N).")
    if min_cluster_size <= 1:
        raise ValueError("min_cluster_size must be >= 2.")

    try:
        import hdbscan  # type: ignore
    except Exception as e:
        raise ImportError("hdbscan is not installed. Install it with: pip install hdbscan") from e

    clusterer = hdbscan.HDBSCAN(
        metric="precomputed",
        min_cluster_size=int(min_cluster_size),
        min_samples=None if min_samples is None else int(min_samples),
    )
    labels = clusterer.fit_predict(D).astype(np.int32)
    probs = getattr(clusterer, "probabilities_", None)
    return labels, None if probs is None else np.asarray(probs, dtype=np.float32)


def tsne_embed_from_distance(D: np.ndarray, perplexity: float = 30.0, random_state: int = 0, n_iter: int = 1000) -> np.ndarray:
    D = np.asarray(D, dtype=np.float32)
    if D.ndim != 2 or D.shape[0] != D.shape[1]:
        raise ValueError("D must be square (N, N).")
    if perplexity >= D.shape[0]:
        raise ValueError(f"perplexity must be < N (got perplexity={perplexity}, N={D.shape[0]}).")

    kwargs = dict(
        n_components=2,
        metric="precomputed",
        perplexity=float(perplexity),
        random_state=int(random_state),
        init="random",
        learning_rate="auto",
    )
    try:
        tsne = TSNE(max_iter=int(n_iter), **kwargs)
    except TypeError:
        tsne = TSNE(n_iter=int(n_iter), **kwargs)
    return tsne.fit_transform(D).astype(np.float32)


def umap_embed_from_distance(
    D: np.ndarray,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    random_state: int = 0,
    n_components: int = 2,
    verbose: bool = True,
) -> np.ndarray:
    D = np.asarray(D, dtype=np.float32)
    if D.ndim != 2 or D.shape[0] != D.shape[1]:
        raise ValueError("D must be square (N, N).")
    if int(n_components) <= 0:
        raise ValueError("n_components must be a positive integer.")

    try:
        import umap  # type: ignore
    except Exception as e:
        raise ImportError("UMAP requires the `umap-learn` package. Install with: pip install umap-learn") from e

    reducer = umap.UMAP(
        n_components=int(n_components),
        metric="precomputed",
        n_neighbors=int(n_neighbors),
        min_dist=float(min_dist),
        random_state=int(random_state),
        verbose=bool(verbose),
    )
    return reducer.fit_transform(D).astype(np.float32, copy=False)


def umap_embed_from_embedding(
    X: np.ndarray,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    random_state: int = 0,
    n_components: int = 2,
    metric: str = "euclidean",
    verbose: bool = False,
) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    if X.ndim != 2:
        raise ValueError("X must be 2D (N, d).")
    if int(n_components) <= 0:
        raise ValueError("n_components must be a positive integer.")

    try:
        import umap  # type: ignore
    except Exception as e:
        raise ImportError("UMAP requires the `umap-learn` package. Install with: pip install umap-learn") from e

    reducer = umap.UMAP(
        n_components=int(n_components),
        metric=str(metric),
        n_neighbors=int(n_neighbors),
        min_dist=float(min_dist),
        random_state=int(random_state),
        verbose=bool(verbose),
    )
    return reducer.fit_transform(X).astype(np.float32, copy=False)


def hdbscan_cluster_from_embedding(
    X: np.ndarray,
    min_cluster_size: int = 3,
    min_samples: Optional[int] = None,
    metric: str = "euclidean",
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    X = np.asarray(X, dtype=np.float64, order="C")
    if X.ndim != 2:
        raise ValueError("X must be 2D (N, d).")
    if min_cluster_size <= 1:
        raise ValueError("min_cluster_size must be >= 2.")

    try:
        import hdbscan  # type: ignore
    except Exception as e:
        raise ImportError("hdbscan is not installed. Install it with: pip install hdbscan") from e

    clusterer = hdbscan.HDBSCAN(
        metric=str(metric),
        min_cluster_size=int(min_cluster_size),
        min_samples=None if min_samples is None else int(min_samples),
    )
    labels = clusterer.fit_predict(X).astype(np.int32)
    probs = getattr(clusterer, "probabilities_", None)
    return labels, None if probs is None else np.asarray(probs, dtype=np.float32)


def hierarchical_cluster_from_embedding(X: np.ndarray, k: int, linkage_method: str = "average") -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    if X.ndim != 2:
        raise ValueError("X must be 2D (N, d).")
    if k <= 0:
        raise ValueError("k must be a positive integer.")

    try:
        model = AgglomerativeClustering(n_clusters=int(k), linkage=str(linkage_method), metric="euclidean")
    except TypeError:
        model = AgglomerativeClustering(n_clusters=int(k), linkage=str(linkage_method), affinity="euclidean")
    return model.fit_predict(X).astype(np.int32)


def embedding_pairwise_distance(X: np.ndarray, metric: str = "euclidean") -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    if X.ndim != 2:
        raise ValueError("X must be 2D (N, d).")
    return pairwise_distances(X, metric=str(metric)).astype(np.float32)


def _normalize_k_values(k_values: Sequence[int], n_samples: int) -> List[int]:
    if n_samples < 3:
        raise ValueError(f"Need at least 3 samples to evaluate clustering k; got N={n_samples}.")
    if not k_values:
        raise ValueError("k_values must be non-empty.")

    out: List[int] = []
    seen: set[int] = set()
    for k in k_values:
        k_i = int(k)
        if k_i not in seen:
            seen.add(k_i)
            out.append(k_i)
    if not out:
        raise ValueError("k_values must contain at least one valid integer.")
    return out


def _evaluate_k_rows(
    X_score: np.ndarray,
    k_values: Sequence[int],
    labels_by_k: Dict[int, np.ndarray],
    penalty_lambda: float = 0.03,
) -> Tuple[int, List[Dict[str, Any]]]:
    from sklearn.metrics import silhouette_score

    X = np.asarray(X_score, dtype=np.float32)
    if X.ndim != 2:
        raise ValueError("X_score must be 2D (N, d).")

    k_list = _normalize_k_values(k_values, n_samples=int(X.shape[0]))
    k_min = min(k_list)
    k_max = max(k_list)
    k_span = max(1, k_max - k_min)
    rows: List[Dict[str, Any]] = []
    valid_rows: List[Dict[str, Any]] = []

    for k in k_list:
        labels = np.asarray(labels_by_k[k], dtype=np.int32)
        if labels.ndim != 1 or labels.shape[0] != X.shape[0]:
            raise ValueError(f"labels for k={k} must have shape (N,), got {labels.shape}.")

        n_clusters = int(np.unique(labels).shape[0])
        penalty = float(penalty_lambda) * (float(k - k_min) / float(k_span)) if k_max > k_min else 0.0
        is_valid = (n_clusters >= 2) and (n_clusters < X.shape[0])
        silhouette = float("nan")
        objective = float("-inf")
        if is_valid:
            try:
                silhouette = float(silhouette_score(X, labels, metric="euclidean"))
                objective = float(silhouette - penalty)
            except Exception:
                is_valid = False

        row = {
            "k": int(k),
            "n_clusters": int(n_clusters),
            "silhouette": float(silhouette),
            "penalty": float(penalty),
            "objective": float(objective),
            "is_valid": bool(is_valid),
        }
        rows.append(row)
        if is_valid:
            valid_rows.append(row)

    if not valid_rows:
        raise ValueError(f"All candidate k values were invalid. Tried k_values={list(k_list)} with N={X.shape[0]}.")
    best = max(valid_rows, key=lambda r: (float(r["objective"]), float(r["silhouette"]), -int(r["k"])))
    return int(best["k"]), rows


def optimize_hierarchical_k_from_embedding(
    X: np.ndarray,
    k_values: Sequence[int],
    linkage_method: str = "average",
    penalty_lambda: float = 0.03,
) -> Tuple[int, np.ndarray, List[Dict[str, Any]]]:
    X = np.asarray(X, dtype=np.float32)
    labels_by_k = {
        k: hierarchical_cluster_from_embedding(X, k=int(k), linkage_method=linkage_method)
        for k in _normalize_k_values(k_values, n_samples=int(X.shape[0]))
    }
    best_k, rows = _evaluate_k_rows(X, list(labels_by_k.keys()), labels_by_k, penalty_lambda)
    return best_k, labels_by_k[best_k].astype(np.int32, copy=False), rows


def optimize_spectral_k_from_affinity(
    A: np.ndarray,
    X_score: np.ndarray,
    k_values: Sequence[int],
    random_state: int = 0,
    penalty_lambda: float = 0.03,
) -> Tuple[int, np.ndarray, List[Dict[str, Any]]]:
    A = np.asarray(A, dtype=np.float32)
    X = np.asarray(X_score, dtype=np.float32)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("A must be square (N, N).")
    if X.ndim != 2 or A.shape[0] != X.shape[0]:
        raise ValueError("A and X_score must have matching sample count N.")

    labels_by_k = {
        k: spectral_cluster_from_affinity(A, k=int(k), random_state=int(random_state))
        for k in _normalize_k_values(k_values, n_samples=int(X.shape[0]))
    }
    best_k, rows = _evaluate_k_rows(X, list(labels_by_k.keys()), labels_by_k, penalty_lambda)
    return best_k, labels_by_k[best_k].astype(np.int32, copy=False), rows


def optimize_kmeans_k_from_embedding(
    X: np.ndarray,
    k_values: Sequence[int],
    random_state: int = 0,
    n_init: int = 20,
    penalty_lambda: float = 0.03,
) -> Tuple[int, np.ndarray, List[Dict[str, Any]]]:
    X = np.asarray(X, dtype=np.float32)
    if X.ndim != 2:
        raise ValueError("X must be 2D (N, d).")
    labels_by_k = {}
    for k in _normalize_k_values(k_values, n_samples=int(X.shape[0])):
        labels_by_k[k] = KMeans(n_clusters=int(k), random_state=int(random_state), n_init=int(n_init)).fit_predict(X).astype(np.int32)
    best_k, rows = _evaluate_k_rows(X, list(labels_by_k.keys()), labels_by_k, penalty_lambda)
    return best_k, labels_by_k[best_k].astype(np.int32, copy=False), rows


def write_k_selection_report(rows: Sequence[Dict[str, Any]], out_csv: Path) -> Path:
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["k", "n_clusters", "silhouette", "penalty", "objective", "is_valid"]
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row[name] for name in fieldnames})
    return out_csv


def plot_k_selection_curve(rows: Sequence[Dict[str, Any]], out_png: Path, title: str) -> Path:
    if len(rows) == 0:
        raise ValueError("rows is empty; nothing to plot.")

    k = np.asarray([int(r["k"]) for r in rows], dtype=np.int32)
    sil = np.asarray([float(r["silhouette"]) for r in rows], dtype=np.float64)
    obj = np.asarray([float(r["objective"]) for r in rows], dtype=np.float64)
    plt.figure(figsize=(7.5, 4.2))
    plt.plot(k, sil, marker="o", linewidth=1.5, label="silhouette")
    plt.plot(k, np.where(np.isfinite(obj), obj, np.nan), marker="s", linewidth=1.5, label="objective")
    plt.xlabel("k")
    plt.ylabel("score")
    plt.title(title)
    plt.grid(alpha=0.2)
    plt.legend(frameon=False)
    plt.tight_layout()

    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=150)
    plt.close()
    return out_png


def save_cluster_snippets(
    audio_path: Path,
    sr: int,
    segs: List[Tuple[int, int]],
    labels: np.ndarray,
    out_dir: Path,
    concat: bool = True,
    sort_mode: str = "input",
    center_features: Optional[np.ndarray] = None,
    write_timeline_csv: bool = False,
    include_noise: bool = True,
    gap_ms: int = 0,
):
    if sort_mode not in {"input", "center"}:
        raise ValueError("sort_mode must be 'input' or 'center'.")
    if write_timeline_csv and not concat:
        raise ValueError("write_timeline_csv=True requires concat=True.")

    labels_arr = np.asarray(labels)
    if labels_arr.shape[0] != len(segs):
        raise ValueError("labels length must match segs length.")

    feat = None
    if sort_mode == "center":
        if center_features is None:
            raise ValueError("center_features is required when sort_mode='center'.")
        feat = np.asarray(center_features)
        if feat.ndim != 2 or feat.shape[0] != len(segs):
            raise ValueError("center_features must have shape (N, D), aligned with segs/labels.")

    out_dir.mkdir(parents=True, exist_ok=True)
    cluster_to_indices: dict[int, List[int]] = {}
    for i, lab in enumerate(labels_arr):
        lab_i = int(lab)
        if lab_i == -1 and not include_noise:
            continue
        cluster_to_indices.setdefault(lab_i, []).append(i)

    cluster_ids = sorted(cluster_to_indices.keys())
    cluster_order: dict[int, np.ndarray] = {}
    cluster_dist: dict[int, np.ndarray] = {}
    for lab in cluster_ids:
        idx = np.asarray(cluster_to_indices[lab], dtype=np.int64)
        if sort_mode == "center":
            assert feat is not None
            dist = np.linalg.norm(feat[idx] - feat[idx].mean(axis=0, keepdims=True), axis=1)
            ord_local = np.argsort(dist, kind="stable")
            cluster_order[lab] = idx[ord_local]
            cluster_dist[lab] = dist[ord_local].astype(np.float64, copy=False)
        else:
            cluster_order[lab] = idx
            cluster_dist[lab] = np.full(idx.shape[0], np.nan, dtype=np.float64)

    gap_len = int(round(gap_ms * 1e-3 * sr))
    gap = np.zeros(gap_len, dtype=np.float32) if gap_len > 0 else None
    concat_handles: dict[int, sf.SoundFile] = {}
    concat_pos: dict[int, int] = {lab: 0 for lab in cluster_ids}
    timeline_rows: dict[int, List[dict]] = {lab: [] for lab in cluster_ids}

    def _cluster_wav_name(lab: int) -> str:
        return f"cluster_{lab:03d}.wav" if lab >= 0 else "cluster_noise.wav"

    def _cluster_csv_name(lab: int) -> str:
        return f"cluster_{lab:03d}_timeline.csv" if lab >= 0 else "cluster_noise_timeline.csv"

    total_items = int(sum(len(v) for v in cluster_order.values()))
    try:
        with sf.SoundFile(audio_path) as snd, tqdm(total=total_items, desc=f"Snippets -> {out_dir.name}", unit="wav") as bar:
            if snd.samplerate != sr:
                raise ValueError(f"Expected {sr} Hz but file has {snd.samplerate} Hz")

            for lab in cluster_ids:
                if concat:
                    concat_handles[lab] = sf.SoundFile(out_dir / _cluster_wav_name(lab), mode="w", samplerate=sr, channels=1, subtype="PCM_16")

                ordered_idx = cluster_order[lab]
                ordered_dist = cluster_dist[lab]
                for rank, (idx_global, dist_to_center) in enumerate(zip(ordered_idx, ordered_dist), start=1):
                    start, end = segs[int(idx_global)]
                    dur = int(max(0, end - start))
                    clip = np.zeros(0, dtype=np.float32)
                    if dur > 0:
                        snd.seek(start)
                        clip = snd.read(dur, dtype="float32", always_2d=True).mean(axis=1)
                        clip = np.asarray(clip, order="C")

                    concat_start = concat_pos[lab]
                    concat_end = concat_start
                    if concat:
                        concat_handles[lab].write(clip)
                        concat_end = concat_start + int(clip.shape[0])
                        concat_pos[lab] = concat_end
                        if gap is not None and rank < len(ordered_idx):
                            concat_handles[lab].write(gap)
                            concat_pos[lab] += gap_len

                    if write_timeline_csv:
                        timeline_rows[lab].append(
                            {
                                "cluster_label": int(lab),
                                "rank_in_cluster": int(rank),
                                "global_segment_index": int(idx_global),
                                "distance_to_center": float(dist_to_center),
                                "source_start_sample": int(start),
                                "source_end_sample": int(end),
                                "source_start_sec": float(start / sr),
                                "source_end_sec": float(end / sr),
                                "concat_start_sample": int(concat_start),
                                "concat_end_sample": int(concat_end),
                                "concat_start_sec": float(concat_start / sr),
                                "concat_end_sec": float(concat_end / sr),
                                "duration_samples": int(dur),
                                "duration_ms": float(dur * 1000.0 / sr),
                            }
                        )
                    bar.update(1)
    finally:
        for handle in concat_handles.values():
            handle.close()

    if write_timeline_csv:
        fieldnames = [
            "cluster_label",
            "rank_in_cluster",
            "global_segment_index",
            "distance_to_center",
            "source_start_sample",
            "source_end_sample",
            "source_start_sec",
            "source_end_sec",
            "concat_start_sample",
            "concat_end_sample",
            "concat_start_sec",
            "concat_end_sec",
            "duration_samples",
            "duration_ms",
        ]
        for lab in cluster_ids:
            with (out_dir / _cluster_csv_name(lab)).open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(timeline_rows[lab])


def write_manifest(segs: List[Tuple[int, int]], labels: np.ndarray, path: Path):
    header = "start_sample,end_sample,label\n"
    rows = [f"{s},{e},{lab}\n" for (s, e), lab in zip(segs, labels)]
    path.write_text(header + "".join(rows), encoding="utf-8")


def _call_spectrogram_power(y: np.ndarray, sr: int, cfg: Config) -> np.ndarray:
    y = bandpass(y.astype(np.float32, copy=False), sr, *cfg.bandpass_hz)
    _, _, Z = stft(
        y,
        fs=sr,
        nperseg=cfg.n_fft,
        noverlap=cfg.n_fft - cfg.hop_fft,
        window="hann",
        padded=False,
        boundary=None,
    )
    return np.square(np.abs(Z), dtype=np.float32)


def _power_to_db(S_power: np.ndarray, floor: float) -> np.ndarray:
    return (10.0 * np.log10(S_power + float(floor))).astype(np.float32)


def _plot_spectrogram_db(ax, S_db: np.ndarray, sr: int, cfg: Config, title: str):
    duration_s = max(1, S_db.shape[1]) * float(cfg.hop_fft) / float(sr)
    extent = [0.0, duration_s, 0.0, float(sr) / 2000.0]
    im = ax.imshow(
        S_db,
        origin="lower",
        aspect="auto",
        extent=extent,
        interpolation="nearest",
    )
    ax.set_title(title)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (kHz)")
    ax.set_ylim(float(cfg.bandpass_hz[0]) / 1000.0, float(cfg.bandpass_hz[1]) / 1000.0)
    return im


def plot_cluster_average_spectrograms(
    audio_path: Path,
    sr: int,
    segs: List[Tuple[int, int]],
    labels: np.ndarray,
    cfg: Config,
    out_dir: Path,
    *,
    n_examples: int = 5,
    include_noise: bool = True,
    random_state: Optional[int] = None,
    show: bool = False,
) -> List[Path]:
    """
    Save per-cluster average spectrograms plus 2x3 grids.

    A cluster average is computed in linear power. For frame t, only calls with
    at least t+1 STFT frames contribute, so the average extends to the longest
    call in that cluster without warping shorter calls.
    """
    labels_arr = np.asarray(labels, dtype=np.int32)
    if labels_arr.ndim != 1 or labels_arr.shape[0] != len(segs):
        raise ValueError("labels must be 1D and aligned with segs.")

    cluster_ids = sorted(int(lab) for lab in np.unique(labels_arr))
    if not include_noise:
        cluster_ids = [lab for lab in cluster_ids if lab != -1]
    if len(cluster_ids) == 0:
        raise ValueError("No clusters to plot.")

    out_dir = Path(out_dir)
    avg_dir = out_dir / "average"
    grid_dir = out_dir / "average_plus_examples"
    avg_dir.mkdir(parents=True, exist_ok=True)
    grid_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(random_state)
    saved: List[Path] = []

    with sf.SoundFile(audio_path) as snd:
        if snd.samplerate != sr:
            raise ValueError(f"Expected {sr} Hz but file has {snd.samplerate} Hz")

        for lab in cluster_ids:
            idx = np.where(labels_arr == lab)[0]
            if idx.size == 0:
                continue

            specs_power: List[np.ndarray] = []
            durations_s: List[float] = []
            for i in idx:
                start, end = segs[int(i)]
                if end <= start:
                    continue
                snd.seek(start)
                y = snd.read(end - start, dtype="float32", always_2d=True).mean(axis=1)
                specs_power.append(_call_spectrogram_power(y, sr, cfg))
                durations_s.append(float(end - start) / float(sr))

            if len(specs_power) == 0:
                continue

            n_freq = int(cfg.n_fft // 2 + 1)
            max_frames = max(S.shape[1] for S in specs_power)
            avg_power = np.zeros((n_freq, max_frames), dtype=np.float64)
            counts = np.zeros((max_frames,), dtype=np.float64)
            for S in specs_power:
                t = S.shape[1]
                avg_power[:, :t] += S.astype(np.float64, copy=False)
                counts[:t] += 1.0
            avg_power /= counts[None, :]
            avg_db = _power_to_db(avg_power.astype(np.float32), cfg.ref_db_floor)

            lab_name = "noise" if lab == -1 else f"{lab:03d}"
            avg_path = avg_dir / f"cluster_{lab_name}_average_spectrogram.png"
            fig, ax = plt.subplots(figsize=(8.5, 3.2))
            im = _plot_spectrogram_db(ax, avg_db, sr, cfg, f"Cluster {lab_name} average spectrogram (N={idx.size})")
            fig.colorbar(im, ax=ax, label="Power (dB)")
            fig.tight_layout()
            fig.savefig(avg_path, dpi=150)
            saved.append(avg_path)
            if show:
                plt.show()
            plt.close(fig)

            take = min(int(n_examples), len(specs_power))
            example_idx = rng.choice(len(specs_power), size=take, replace=False) if take > 0 else np.array([], dtype=int)
            grid_path = grid_dir / f"cluster_{lab_name}_average_plus_examples.png"
            fig, axes = plt.subplots(2, 3, figsize=(12, 6.8))
            axes_flat = axes.ravel()
            im = _plot_spectrogram_db(axes_flat[0], avg_db, sr, cfg, f"Average (N={idx.size})")
            for slot, local_i in enumerate(example_idx, start=1):
                call_idx = int(idx[int(local_i)])
                call_db = _power_to_db(specs_power[int(local_i)], cfg.ref_db_floor)
                _plot_spectrogram_db(
                    axes_flat[slot],
                    call_db,
                    sr,
                    cfg,
                    f"Call {call_idx} ({durations_s[int(local_i)] * 1000.0:.0f} ms)",
                )
            for ax in axes_flat[1 + take :]:
                ax.axis("off")
            fig.colorbar(im, ax=axes_flat.tolist(), label="Power (dB)", shrink=0.82)
            fig.suptitle(f"Cluster {lab_name}: average and random calls", y=0.98)
            fig.savefig(grid_path, dpi=150, bbox_inches="tight")
            saved.append(grid_path)
            if show:
                plt.show()
            plt.close(fig)

    if len(saved) == 0:
        raise ValueError("No cluster spectrogram plots were generated.")
    return saved


def plot_cluster_spectra_from_db_vectors(
    spectra_db: np.ndarray,
    labels: np.ndarray,
    cfg: Config,
    out_dir: Path,
    *,
    include_noise: bool = True,
    alpha_individual: float = 0.12,
    lw_individual: float = 0.5,
    lw_mean: float = 2.2,
    shared_ylim: bool = True,
    show: bool = False,
    xlim_to_bandpass: bool = True,
) -> List[Path]:
    X = np.asarray(spectra_db, dtype=np.float32)
    y = np.asarray(labels, dtype=np.int32)
    if X.ndim != 2:
        raise ValueError("spectra_db must be 2D with shape (N, F).")
    if y.ndim != 1:
        raise ValueError("labels must be 1D with shape (N,).")
    if X.shape[0] != y.shape[0]:
        raise ValueError(f"spectra_db and labels must have same N. Got {X.shape[0]} vs {y.shape[0]}.")

    expected_F = int(cfg.n_fft // 2 + 1)
    if X.shape[1] != expected_F:
        raise ValueError(f"spectra_db second dimension must be {expected_F} (from cfg.n_fft), got {X.shape[1]}.")

    cluster_ids = sorted(int(l) for l in np.unique(y))
    if not include_noise:
        cluster_ids = [lab for lab in cluster_ids if lab != -1]
    if len(cluster_ids) == 0:
        raise ValueError("No valid clusters to plot after applying include_noise policy.")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    freqs_khz = np.linspace(0.0, float(cfg.sample_rate) / 2.0, expected_F, endpoint=True) / 1000.0

    y_limits: Optional[Tuple[float, float]] = None
    if shared_ylim:
        pooled = [X[np.where(y == lab)[0]].reshape(-1) for lab in cluster_ids if np.where(y == lab)[0].size > 0]
        if len(pooled) == 0:
            raise ValueError("No cluster members found to compute shared y-limits.")
        pooled_vals = np.concatenate(pooled)
        lo = float(np.nanpercentile(pooled_vals, 1.0))
        hi = float(np.nanpercentile(pooled_vals, 99.0))
        if not np.isfinite(lo) or not np.isfinite(hi):
            raise ValueError("Encountered non-finite values while computing y-limits.")
        pad = 1.0 if hi <= lo else 0.05 * (hi - lo)
        y_limits = (lo - pad, hi + pad)

    saved_paths: List[Path] = []
    for lab in cluster_ids:
        idx = np.where(y == lab)[0]
        if idx.size == 0:
            continue
        specs = X[idx]
        mean_spec = specs.mean(axis=0)

        plt.figure(figsize=(7.0, 3.2))
        for s in specs:
            plt.plot(freqs_khz, s, alpha=float(alpha_individual), linewidth=float(lw_individual), color="C0")
        plt.plot(freqs_khz, mean_spec, linewidth=float(lw_mean), color="black")
        plt.xlabel("Frequency (kHz)")
        plt.ylabel("Level (dB)")
        plt.title(f"Cluster {'noise' if lab == -1 else lab} mean spectrum (N={idx.size})")
        if xlim_to_bandpass:
            bp_lo, bp_hi = cfg.bandpass_hz
            plt.xlim(float(bp_lo) / 1000.0, float(bp_hi) / 1000.0)
        if y_limits is not None:
            plt.ylim(y_limits[0], y_limits[1])
        plt.tight_layout()

        out_png = out_dir / ("cluster_noise_spectrum.png" if lab == -1 else f"cluster_{lab:03d}_spectrum.png")
        plt.savefig(out_png, dpi=150)
        saved_paths.append(out_png)
        if show:
            plt.show()
        plt.close()

    if len(saved_paths) == 0:
        raise ValueError("No spectrum plots were generated.")
    return saved_paths
