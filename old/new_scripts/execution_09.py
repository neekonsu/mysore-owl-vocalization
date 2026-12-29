
#%%
from pathlib import Path
import math
import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from tqdm import tqdm
import library as lib


#%% -------------------------------------------------------------------
# Paths and config (keep your style)
AUDIO_FILE = (Path(__file__).parent / ".." / "data" / "nestingbox1"
              / "20240927_204919" / "combined_audio.w64").resolve(strict=True)

BASE_OUT = (Path(__file__).parent / "cluster_wavs_dtw").resolve()
PLOTS_OUT = (BASE_OUT / "plots").resolve()      # shared detection/validation plots
VAL_OUT   = (BASE_OUT / "validation").resolve() # shared validation audio

for d in (BASE_OUT, PLOTS_OUT, VAL_OUT):
    d.mkdir(parents=True, exist_ok=True)
def _fmt(x) -> str:
    # safe string for filenames
    if isinstance(x, float):
        return f"{x:.4g}".replace(".", "p")
    return str(x)

print(f"config loaded")
#%% -------------------------------------------------------------------
# Config FIRST (must exist before cache tag)
cfg = lib.Config()

# MFCC/DTW parameters (must exist before cache tag too)
N_MFCC = 20
N_MELS = 40
N_FFT  = 1024
HOP    = 512
WIN    = None
DELTA_WIDTH = 2
DTW_WINDOW_RATIO = 0.15  # Sakoe鈥揅hiba band ratio

FMIN, FMAX = cfg.bandpass_hz

def _fmt(x) -> str:
    if isinstance(x, float):
        return f"{x:.4g}".replace(".", "p")
    return str(x)

# Parameterized cache filenames
# UMAP embedding for clustering (NEW)
UMAP_EMBED_DIM = 30          # cluster in this space (try 10鈥?0)
UMAP_N_NEIGHBORS = 15       # UMAP local neighborhood size (try 10鈥?0) 
UMAP_MIN_DIST = 0.1 #
UMAP_RANDOM_STATE = 0
UMAP_VERBOSE = True          # shows progress output during fit

'''
CACHE_TAG = "_".join([
    f"sr{cfg.sample_rate}",
    f"bp{int(FMIN)}-{int(FMAX)}",
    f"chunk{cfg.chunk_sec}",
    f"rmsw{cfg.rms_win_ms}",
    f"rmsh{cfg.rms_hop_ms}",
    f"sigHi{_fmt(cfg.sigma_mult_hi)}",
    f"sigLo{_fmt(cfg.sigma_mult_lo)}",
    f"hang{cfg.hangover_ms}",
    f"pre{cfg.preroll_ms}",
    f"minseg{cfg.min_seg_ms}",
    f"merge{cfg.merge_gap_ms}",
    f"mfcc{N_MFCC}",
    f"mels{N_MELS}",
    f"fft{N_FFT}",
    f"hop{HOP}",
    f"dW{DELTA_WIDTH}",
    f"dtwW{_fmt(DTW_WINDOW_RATIO)}",
])
'''
CACHE_D  = (BASE_OUT / f"D_dtw.npy").resolve()
print(f"cache tag settled")


#%% -------------------------------------------------------------------
# Sanity check: ensure the functions you pasted exist in *your* library.py
REQUIRED = [
    "compute_mfcc",
    "compute_delta",
    "compute_delta_delta",
    "stack_mfcc_deltas",
    "dtw_distance",
    "pairwise_dtw_distance_matrix",
    "distance_to_affinity_rbf",
    "hierarchical_cluster_from_distance",
    "spectral_cluster_from_affinity",
    "hdbscan_cluster_from_distance",
    "tsne_embed_from_distance",
    "iter_audio_chunks",
    "detect_segments",
    "bandpass",
    "save_cluster_snippets",
    "write_manifest",
    "compute_segment_durations",
    "plot_duration_histogram",
    "concat_calls_sorted_by_duration",
    "optimize_hierarchical_k_from_embedding",
    "optimize_spectral_k_from_affinity",
    "optimize_kmeans_k_from_embedding",
    "write_k_selection_report",
    "plot_k_selection_curve",
    "plot_cluster_spectra_from_db_vectors",
    "plot_cluster_average_spectrograms",
    "segment_spectro_db",
]
missing = [n for n in REQUIRED if not hasattr(lib, n)]
if missing:
    raise AttributeError(
        "Your library.py is missing these required functions:\n"
        + "\n".join(f"  - {m}" for m in missing)
        + "\n\nMake sure your appended DTW/MFCC block is actually saved in library.py."
    )


#%% -------------------------------------------------------------------
# Plot helper (keeps your label 鈫?cluster_wav naming verification vibe)
def plot_scatter(title: str, XY: np.ndarray, labels: np.ndarray, save_path: Path | None = None):
    uniq = np.unique(labels)
    lab2idx = {lab: i for i, lab in enumerate(uniq)}
    colors = np.vectorize(lab2idx.get)(labels)
    cmap   = plt.cm.get_cmap('tab10', max(len(uniq), 1))

    plt.figure(figsize=(7.5, 5.5))
    plt.title(title)
    plt.scatter(XY[:,0], XY[:,1], c=colors, cmap=cmap, s=8)

    handles = []
    for lab, i in lab2idx.items():
        label_str = "noise" if lab == -1 else f"cluster_{lab:03d}.wav"
        handles.append(Line2D([], [], marker='o', linestyle='', color=cmap(i), markersize=6, label=label_str))
    plt.legend(handles=handles, frameon=False, title="Concatenated snippet")
    plt.xlabel("dim-1")
    plt.ylabel("dim-2")
    plt.tight_layout()

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150)
    plt.show()
    plt.close()


#%% -------------------------------------------------------------------
# Detection + feature extraction (MFCC on BANDPASSED segment)
info = sf.info(str(AUDIO_FILE))
total_seconds = info.frames / info.samplerate
total_chunks = math.ceil(total_seconds / cfg.chunk_sec)

all_segs = []   # list[(start_abs, end_abs)]
all_seqs = []   # list[np.ndarray] each (T_i, 3*n_mfcc)
all_spec_db = []  # list[np.ndarray] each (F,)

# MFCC parameters (baseline)
N_MFCC = 20
N_MELS = 40
N_FFT = 1024          # matches your library default compute_mfcc
HOP = 512             # matches your library default compute_mfcc
WIN = None            # defaults to n_fft inside compute_mfcc
DELTA_WIDTH = 2
DTW_WINDOW_RATIO = 0.15  # Sakoe-Chiba band ratio for DTW

FMIN, FMAX = cfg.bandpass_hz  # MFCC computed on bandpassed audio

# Stream chunks (keep the working structure)
for chunk_idx, (chunk, offset) in enumerate(
    tqdm(lib.iter_audio_chunks(AUDIO_FILE, cfg, show_pbar=False),
         total=total_chunks, desc="Chunks", unit="chunk")
):
    with tqdm(total=2, desc=f"Chunk {chunk_idx} steps", leave=False) as pbar:
        # 1) Detect segments (your working detector)
        pbar.set_postfix_str("Bandpass+Detect")
        chunk_bp = lib.bandpass(chunk.astype(np.float32), cfg.sample_rate, float(FMIN), float(FMAX))
        segs = lib.detect_segments(chunk_bp, cfg.sample_rate, cfg, progress=False, chunk_offset=offset, do_bandpass=False)
        pbar.update(1)

        # 2) For each segment: slice waveform -> bandpass -> MFCC -> delta -> delta2 -> stack
        pbar.set_postfix_str("MFCC+delta+delta2")
        for (s_abs, e_abs) in tqdm(segs, desc=f"Feats c{chunk_idx}", leave=False, unit="seg"):
            s_rel = int(s_abs - offset)
            e_rel = int(e_abs - offset)
            if s_rel < 0 or e_rel > len(chunk) or e_rel <= s_rel:
                continue

            y_seg = chunk_bp[s_rel:e_rel].astype(np.float32)

            mfcc = lib.compute_mfcc(
                y=y_seg,
                sr=cfg.sample_rate,
                n_mfcc=N_MFCC,
                n_fft=N_FFT,
                hop_length=HOP,
                win_length=WIN,
                n_mels=N_MELS,
                fmin=float(FMIN),
                fmax=float(FMAX),
                include_c0=True,
            )
            d1 = lib.compute_delta(mfcc, width=DELTA_WIDTH)
            d2 = lib.compute_delta_delta(mfcc, width=DELTA_WIDTH)
            seq = lib.stack_mfcc_deltas(mfcc, d1, d2)   # (T, 39)
            mu = seq.mean(axis=0, keepdims=True)
            sd = seq.std(axis=0, keepdims=True) + 1e-8
            seq = (seq - mu) / sd   # per-segment normalization
            spec_db = lib.segment_spectro_db(y_seg, cfg.sample_rate, cfg)

            all_segs.append((int(s_abs), int(e_abs)))
            all_seqs.append(seq)
            all_spec_db.append(spec_db)

        pbar.update(1)

assert len(all_segs) > 0, "No segments detected 鈥?adjust detection params."
print(f"Detected calls: N={len(all_segs)}")
SPEC_DB = np.asarray(all_spec_db, dtype=np.float32)
assert SPEC_DB.shape[0] == len(all_segs), "Spectrum vectors and segment count mismatch."
print("SPEC_DB:", SPEC_DB.shape, SPEC_DB.dtype)


#%% -------------------------------------------------------------------
# Keep your existing validation artifacts: duration hist + concat-by-duration
durs_ms = lib.compute_segment_durations(all_segs, cfg.sample_rate, unit="ms")
lib.plot_duration_histogram(
    durs_ms, bins="auto", unit="ms", log_x=False, show=True,
    save_path=PLOTS_OUT / "duration_hist_ms.png"
)

_ = lib.concat_calls_sorted_by_duration(
    audio_path=AUDIO_FILE,
    sr=cfg.sample_rate,
    segs=all_segs,
    out_wav=VAL_OUT / "calls_short_to_long.wav",
    gap_ms=100,
    limit=None,
)
print("Wrote validation WAV:", (VAL_OUT / "calls_short_to_long.wav").resolve())


#%% -------------------------------------------------------------------
# DTW distance matrix (progress bar inside your library function)
if CACHE_D.exists():
    D = np.load(CACHE_D)
    if D.shape != (len(all_seqs), len(all_seqs)):
        print("Cached D shape mismatch; recomputing...")
        CACHE_D.unlink(missing_ok=True)
        D = None
else:
    D = None

if D is None:
    print("Computing DTW distance matrix (O(N^2) classic DTW)...")
    D = lib.pairwise_dtw_distance_matrix(all_seqs, show_progress=True, dtype=np.float32, window_ratio=float(DTW_WINDOW_RATIO))
    np.save(CACHE_D, D)
    print("Saved:", CACHE_D.resolve())

print("D:", D.shape, D.dtype)

#%%
# Shared auto-k selection config for fixed-k methods
K_VALUES = list(range(3, 9))
K_PENALTY_LAMBDA = 0.03
KMEANS_N_INIT = 20
KMEANS_RANDOM_STATE = 0

# Toggle optimized-k vs manual-k per method.
USE_OPTIMIZED_K_HIER = False
USE_OPTIMIZED_K_SPEC = False
USE_OPTIMIZED_K_KMEANS = False

# Manual k fallbacks (used when corresponding USE_OPTIMIZED_* is False)
K_HIER_MANUAL = 7
K_SPEC_MANUAL = 7
K_KMEANS_MANUAL = 7

# Toggle which pipeline branches to run.
RUN_WITH_UMAP = True
RUN_WITHOUT_UMAP = False

# K-means needs vector features. In without-UMAP mode, enable this to run
# K-means directly on distance rows (X=D). Keep False to skip.
RUN_KMEANS_WITHOUT_UMAP = False

# Silence inserted between calls in each per-cluster concatenated validation WAV.
CLUSTER_CONCAT_GAP_MS = 100


def _count_clusters(labels: np.ndarray) -> int:
    labs = set(np.asarray(labels).tolist())
    return len(labs) - (1 if -1 in labs else 0)


def _noise_frac(labels: np.ndarray) -> float:
    return float(np.mean(np.asarray(labels) == -1))


def _make_pipeline_dirs(tag: str) -> dict[str, Path]:
    root = (BASE_OUT / tag).resolve()
    plots = (root / 'plots').resolve()
    eval_out = (root / 'evaluation').resolve()
    out_hdb = (root / 'hdbscan').resolve()
    out_hier = (root / 'hier_avg').resolve()
    out_spec = (root / 'spectral').resolve()
    out_kmeans = (root / 'kmeans').resolve()
    for d in (root, plots, eval_out, out_hdb, out_hier, out_spec, out_kmeans):
        d.mkdir(parents=True, exist_ok=True)
    return {
        'root': root,
        'plots': plots,
        'eval': eval_out,
        'hdb': out_hdb,
        'hier': out_hier,
        'spec': out_spec,
        'kmeans': out_kmeans,
    }


def _score_labels_from_distance(D_in: np.ndarray, labels_in: np.ndarray) -> tuple[float, bool]:
    from sklearn.metrics import silhouette_score

    labels_in = np.asarray(labels_in, dtype=np.int32)
    n = labels_in.shape[0]
    n_clusters = int(np.unique(labels_in).shape[0])
    if n_clusters < 2 or n_clusters >= n:
        return float('nan'), False
    try:
        s = float(silhouette_score(D_in, labels_in, metric='precomputed'))
        return s, True
    except Exception:
        return float('nan'), False


def _optimize_hierarchical_k_from_distance(
    D_in: np.ndarray,
    k_values: list[int],
    linkage_method: str = 'average',
    penalty_lambda: float = 0.03,
) -> tuple[int, np.ndarray, list[dict]]:
    k_sorted = sorted({int(k) for k in k_values})
    if not k_sorted:
        raise ValueError('k_values must be non-empty.')
    k_min, k_max = min(k_sorted), max(k_sorted)
    k_span = max(1, k_max - k_min)

    rows: list[dict] = []
    labels_by_k: dict[int, np.ndarray] = {}

    for k in k_sorted:
        labels = lib.hierarchical_cluster_from_distance(D_in, k=int(k), linkage_method=linkage_method)
        labels_by_k[k] = labels
        sil, is_valid = _score_labels_from_distance(D_in, labels)
        penalty = float(penalty_lambda) * (float(k - k_min) / float(k_span)) if k_max > k_min else 0.0
        objective = float(sil - penalty) if is_valid else float('-inf')
        rows.append(
            {
                'k': int(k),
                'n_clusters': int(np.unique(labels).shape[0]),
                'silhouette': float(sil),
                'penalty': float(penalty),
                'objective': float(objective),
                'is_valid': bool(is_valid),
            }
        )

    valid_rows = [r for r in rows if bool(r['is_valid'])]
    if not valid_rows:
        raise ValueError(f'All candidate k invalid for distance-based hierarchical. k_values={k_sorted}')

    best = max(valid_rows, key=lambda r: (float(r['objective']), float(r['silhouette']), -int(r['k'])))
    best_k = int(best['k'])
    return best_k, labels_by_k[best_k].astype(np.int32, copy=False), rows


def _optimize_spectral_k_from_distance(
    D_in: np.ndarray,
    k_values: list[int],
    random_state: int = 0,
    penalty_lambda: float = 0.03,
) -> tuple[int, np.ndarray, list[dict]]:
    A_in = lib.distance_to_affinity_rbf(D_in, sigma=None)
    k_sorted = sorted({int(k) for k in k_values})
    if not k_sorted:
        raise ValueError('k_values must be non-empty.')
    k_min, k_max = min(k_sorted), max(k_sorted)
    k_span = max(1, k_max - k_min)

    rows: list[dict] = []
    labels_by_k: dict[int, np.ndarray] = {}

    for k in k_sorted:
        labels = lib.spectral_cluster_from_affinity(A_in, k=int(k), random_state=int(random_state))
        labels_by_k[k] = labels
        sil, is_valid = _score_labels_from_distance(D_in, labels)
        penalty = float(penalty_lambda) * (float(k - k_min) / float(k_span)) if k_max > k_min else 0.0
        objective = float(sil - penalty) if is_valid else float('-inf')
        rows.append(
            {
                'k': int(k),
                'n_clusters': int(np.unique(labels).shape[0]),
                'silhouette': float(sil),
                'penalty': float(penalty),
                'objective': float(objective),
                'is_valid': bool(is_valid),
            }
        )

    valid_rows = [r for r in rows if bool(r['is_valid'])]
    if not valid_rows:
        raise ValueError(f'All candidate k invalid for distance-based spectral. k_values={k_sorted}')

    best = max(valid_rows, key=lambda r: (float(r['objective']), float(r['silhouette']), -int(r['k'])))
    best_k = int(best['k'])
    return best_k, labels_by_k[best_k].astype(np.int32, copy=False), rows


def _compute_xy_without_umap(D_in: np.ndarray) -> np.ndarray:
    n = int(D_in.shape[0])
    if n < 4:
        return np.column_stack([np.arange(n, dtype=np.float32), np.zeros(n, dtype=np.float32)])

    perplexity = min(30.0, max(2.0, float(n - 1) / 3.0))
    print(f'Computing no-UMAP 2D view (t-SNE on D, perplexity={perplexity:.2f}) ...')
    return lib.tsne_embed_from_distance(D_in, perplexity=float(perplexity), random_state=0, n_iter=1000)


def _export_method_outputs(
    pipeline_tag: str,
    method_name: str,
    method_key: str,
    labels: np.ndarray,
    XY: np.ndarray,
    method_out_dir: Path,
    plots_out_dir: Path,
    center_features: np.ndarray | None,
) -> None:
    uniq, cnt = np.unique(labels, return_counts=True)
    print(f'[{pipeline_tag}|{method_name}] cluster sizes:', dict(zip(uniq.tolist(), cnt.tolist())))

    plot_scatter(
        f'{method_name} ({pipeline_tag})',
        XY,
        labels,
        save_path=plots_out_dir / f'scatter_{method_key}.png',
    )

    sort_mode = 'center' if center_features is not None else 'input'
    lib.save_cluster_snippets(
        AUDIO_FILE,
        cfg.sample_rate,
        all_segs,
        labels,
        method_out_dir,
        concat=True,
        sort_mode=sort_mode,
        center_features=center_features,
        write_timeline_csv=True,
        include_noise=True,
        gap_ms=CLUSTER_CONCAT_GAP_MS,
    )
    lib.write_manifest(all_segs, labels, method_out_dir / 'manifest.csv')

    spectrum_paths = lib.plot_cluster_spectra_from_db_vectors(
        spectra_db=SPEC_DB,
        labels=labels,
        cfg=cfg,
        out_dir=method_out_dir / 'spectra_profiles',
        include_noise=True,
        alpha_individual=0.12,
        lw_individual=0.5,
        lw_mean=2.2,
        shared_ylim=True,
        show=False,
        xlim_to_bandpass=True,
    )
    print(
        f'[{pipeline_tag}|{method_name}] spectrum profiles: {len(spectrum_paths)} files -> '
        f"{(method_out_dir / 'spectra_profiles').resolve()}"
    )

    spectrogram_paths = lib.plot_cluster_average_spectrograms(
        audio_path=AUDIO_FILE,
        sr=cfg.sample_rate,
        segs=all_segs,
        labels=labels,
        cfg=cfg,
        out_dir=method_out_dir / 'spectrograms',
        n_examples=5,
        include_noise=True,
        random_state=None,
        show=False,
    )
    print(
        f'[{pipeline_tag}|{method_name}] average spectrogram plots: {len(spectrogram_paths)} files -> '
        f"{(method_out_dir / 'spectrograms').resolve()}"
    )
    print(f'[{pipeline_tag}|{method_name}] outputs:', method_out_dir.resolve())


def _run_pipeline(pipeline_tag: str, *, use_umap_for_clustering: bool, XY: np.ndarray, Z: np.ndarray | None) -> None:
    dirs = _make_pipeline_dirs(pipeline_tag)
    center_features = Z if use_umap_for_clustering else None

    # -------------------------------------------------------------------
    # Clustering 1: HDBSCAN
    TARGET_MIN_K, TARGET_MAX_K = 3, 8
    MCS_GRID = [3, 4, 5, 6, 8, 10, 12]
    MS_GRID  = [1, 2, 3, 4, 5, None]
    best = None  # (score, mcs, ms, labels, probs, k, noise)

    for mcs in MCS_GRID:
        for ms in MS_GRID:
            if use_umap_for_clustering:
                assert Z is not None
                labels, probs = lib.hdbscan_cluster_from_embedding(Z, min_cluster_size=int(mcs), min_samples=ms)
            else:
                labels, probs = lib.hdbscan_cluster_from_distance(D, min_cluster_size=int(mcs), min_samples=ms)

            k = _count_clusters(labels)
            noise = _noise_frac(labels)
            if TARGET_MIN_K <= k <= TARGET_MAX_K:
                cand = (noise, mcs, ms, labels, probs, k, noise)
                if best is None or cand[0] < best[0]:
                    best = cand

    if best is None:
        print(f'[{pipeline_tag}|HDBSCAN] WARN: no setting produced 3-8 clusters; fallback.')
        if use_umap_for_clustering:
            assert Z is not None
            labels_hdb, probs = lib.hdbscan_cluster_from_embedding(Z, min_cluster_size=3, min_samples=None)
        else:
            labels_hdb, probs = lib.hdbscan_cluster_from_distance(D, min_cluster_size=3, min_samples=None)
    else:
        _, mcs, ms, labels_hdb, probs, k, noise = best
        print(f'[{pipeline_tag}|HDBSCAN] min_cluster_size={mcs}, min_samples={ms} -> k={k}, noise={noise:.2%}')

    _export_method_outputs(
        pipeline_tag=pipeline_tag,
        method_name='HDBSCAN on DTW(MFCC+delta+delta2)',
        method_key='hdbscan',
        labels=labels_hdb,
        XY=XY,
        method_out_dir=dirs['hdb'],
        plots_out_dir=dirs['plots'],
        center_features=center_features,
    )

    # -------------------------------------------------------------------
    # Clustering 2: Hierarchical
    if use_umap_for_clustering:
        assert Z is not None
        if USE_OPTIMIZED_K_HIER:
            best_k_hier, labels_hier, rows_hier = lib.optimize_hierarchical_k_from_embedding(
                Z,
                k_values=K_VALUES,
                linkage_method='average',
                penalty_lambda=K_PENALTY_LAMBDA,
            )
            lib.write_k_selection_report(rows_hier, dirs['eval'] / 'hier_k_eval.csv')
            lib.plot_k_selection_curve(rows_hier, dirs['eval'] / 'hier_k_curve.png', title=f'Hierarchical k selection ({pipeline_tag})')
            best_row_hier = next(r for r in rows_hier if int(r['k']) == int(best_k_hier))
            print(f"[{pipeline_tag}|HIER] selected k={best_k_hier} (objective={best_row_hier['objective']:.4f}, silhouette={best_row_hier['silhouette']:.4f})")
        else:
            best_k_hier = int(K_HIER_MANUAL)
            labels_hier = lib.hierarchical_cluster_from_embedding(Z, k=best_k_hier, linkage_method='average')
            print(f'[{pipeline_tag}|HIER] using manual k={best_k_hier}')
    else:
        if USE_OPTIMIZED_K_HIER:
            best_k_hier, labels_hier, rows_hier = _optimize_hierarchical_k_from_distance(
                D,
                k_values=K_VALUES,
                linkage_method='average',
                penalty_lambda=K_PENALTY_LAMBDA,
            )
            lib.write_k_selection_report(rows_hier, dirs['eval'] / 'hier_k_eval.csv')
            lib.plot_k_selection_curve(rows_hier, dirs['eval'] / 'hier_k_curve.png', title=f'Hierarchical k selection ({pipeline_tag})')
            best_row_hier = next(r for r in rows_hier if int(r['k']) == int(best_k_hier))
            print(f"[{pipeline_tag}|HIER] selected k={best_k_hier} (objective={best_row_hier['objective']:.4f}, silhouette={best_row_hier['silhouette']:.4f})")
        else:
            best_k_hier = int(K_HIER_MANUAL)
            labels_hier = lib.hierarchical_cluster_from_distance(D, k=best_k_hier, linkage_method='average')
            print(f'[{pipeline_tag}|HIER] using manual k={best_k_hier}')

    _export_method_outputs(
        pipeline_tag=pipeline_tag,
        method_name=f'Hierarchical average (k={best_k_hier})',
        method_key='hier',
        labels=labels_hier,
        XY=XY,
        method_out_dir=dirs['hier'],
        plots_out_dir=dirs['plots'],
        center_features=center_features,
    )

    # -------------------------------------------------------------------
    # Clustering 3: Spectral
    if use_umap_for_clustering:
        assert Z is not None
        Dz = lib.embedding_pairwise_distance(Z, metric='euclidean')
        A = lib.distance_to_affinity_rbf(Dz, sigma=None)
        if USE_OPTIMIZED_K_SPEC:
            best_k_spec, labels_spec, rows_spec = lib.optimize_spectral_k_from_affinity(
                A,
                X_score=Z,
                k_values=K_VALUES,
                random_state=0,
                penalty_lambda=K_PENALTY_LAMBDA,
            )
            lib.write_k_selection_report(rows_spec, dirs['eval'] / 'spec_k_eval.csv')
            lib.plot_k_selection_curve(rows_spec, dirs['eval'] / 'spec_k_curve.png', title=f'Spectral k selection ({pipeline_tag})')
            best_row_spec = next(r for r in rows_spec if int(r['k']) == int(best_k_spec))
            print(f"[{pipeline_tag}|SPEC] selected k={best_k_spec} (objective={best_row_spec['objective']:.4f}, silhouette={best_row_spec['silhouette']:.4f})")
        else:
            best_k_spec = int(K_SPEC_MANUAL)
            labels_spec = lib.spectral_cluster_from_affinity(A, k=best_k_spec, random_state=0)
            print(f'[{pipeline_tag}|SPEC] using manual k={best_k_spec}')
    else:
        if USE_OPTIMIZED_K_SPEC:
            best_k_spec, labels_spec, rows_spec = _optimize_spectral_k_from_distance(
                D,
                k_values=K_VALUES,
                random_state=0,
                penalty_lambda=K_PENALTY_LAMBDA,
            )
            lib.write_k_selection_report(rows_spec, dirs['eval'] / 'spec_k_eval.csv')
            lib.plot_k_selection_curve(rows_spec, dirs['eval'] / 'spec_k_curve.png', title=f'Spectral k selection ({pipeline_tag})')
            best_row_spec = next(r for r in rows_spec if int(r['k']) == int(best_k_spec))
            print(f"[{pipeline_tag}|SPEC] selected k={best_k_spec} (objective={best_row_spec['objective']:.4f}, silhouette={best_row_spec['silhouette']:.4f})")
        else:
            best_k_spec = int(K_SPEC_MANUAL)
            A = lib.distance_to_affinity_rbf(D, sigma=None)
            labels_spec = lib.spectral_cluster_from_affinity(A, k=best_k_spec, random_state=0)
            print(f'[{pipeline_tag}|SPEC] using manual k={best_k_spec}')

    _export_method_outputs(
        pipeline_tag=pipeline_tag,
        method_name=f'Spectral (k={best_k_spec})',
        method_key='spectral',
        labels=labels_spec,
        XY=XY,
        method_out_dir=dirs['spec'],
        plots_out_dir=dirs['plots'],
        center_features=center_features,
    )

    # -------------------------------------------------------------------
    # Clustering 4: K-means
    if (not use_umap_for_clustering) and (not RUN_KMEANS_WITHOUT_UMAP):
        print(f'[{pipeline_tag}|KMEANS] skipped (RUN_KMEANS_WITHOUT_UMAP=False).')
    else:
        from sklearn.cluster import KMeans

        X_kmeans = Z if use_umap_for_clustering else D
        if USE_OPTIMIZED_K_KMEANS:
            best_k_kmeans, labels_kmeans, rows_kmeans = lib.optimize_kmeans_k_from_embedding(
                X_kmeans,
                k_values=K_VALUES,
                random_state=KMEANS_RANDOM_STATE,
                n_init=KMEANS_N_INIT,
                penalty_lambda=K_PENALTY_LAMBDA,
            )
            lib.write_k_selection_report(rows_kmeans, dirs['eval'] / 'kmeans_k_eval.csv')
            lib.plot_k_selection_curve(rows_kmeans, dirs['eval'] / 'kmeans_k_curve.png', title=f'K-means k selection ({pipeline_tag})')
            best_row_kmeans = next(r for r in rows_kmeans if int(r['k']) == int(best_k_kmeans))
            print(f"[{pipeline_tag}|KMEANS] selected k={best_k_kmeans} (objective={best_row_kmeans['objective']:.4f}, silhouette={best_row_kmeans['silhouette']:.4f})")
        else:
            best_k_kmeans = int(K_KMEANS_MANUAL)
            labels_kmeans = KMeans(
                n_clusters=best_k_kmeans,
                random_state=KMEANS_RANDOM_STATE,
                n_init=KMEANS_N_INIT,
            ).fit_predict(X_kmeans)
            print(f'[{pipeline_tag}|KMEANS] using manual k={best_k_kmeans}')

        kmeans_center = X_kmeans if use_umap_for_clustering else None
        _export_method_outputs(
            pipeline_tag=pipeline_tag,
            method_name=f'K-means (k={best_k_kmeans})',
            method_key='kmeans',
            labels=labels_kmeans,
            XY=XY,
            method_out_dir=dirs['kmeans'],
            plots_out_dir=dirs['plots'],
            center_features=kmeans_center,
        )

    print(f'[{pipeline_tag}] done.')


#%% -------------------------------------------------------------------
# Prepare and run selected pipeline branches
if RUN_WITH_UMAP:
    print(f'Computing UMAP embedding from DTW distances -> Z (N={D.shape[0]}, dim={UMAP_EMBED_DIM}) ...')
    Z_umap = lib.umap_embed_from_distance(
        D,
        n_neighbors=int(UMAP_N_NEIGHBORS),
        min_dist=float(UMAP_MIN_DIST),
        random_state=int(UMAP_RANDOM_STATE),
        n_components=int(UMAP_EMBED_DIM),
        verbose=bool(UMAP_VERBOSE),
    )
    print('Z_umap:', Z_umap.shape, Z_umap.dtype)

    print('Computing 2D view from Z_umap for visualization (UMAP on embedding)...')
    XY_umap = lib.umap_embed_from_embedding(
        Z_umap,
        n_neighbors=int(UMAP_N_NEIGHBORS),
        min_dist=float(UMAP_MIN_DIST),
        random_state=int(UMAP_RANDOM_STATE),
        n_components=2,
        metric='euclidean',
        verbose=False,
    )
    print('XY_umap:', XY_umap.shape, XY_umap.dtype)
    _run_pipeline('with_umap', use_umap_for_clustering=True, XY=XY_umap, Z=Z_umap)

if RUN_WITHOUT_UMAP:
    XY_no_umap = _compute_xy_without_umap(D)
    print('XY_no_umap:', XY_no_umap.shape, XY_no_umap.dtype)
    _run_pipeline('without_umap', use_umap_for_clustering=False, XY=XY_no_umap, Z=None)

print('All selected pipelines complete.')

# %%
