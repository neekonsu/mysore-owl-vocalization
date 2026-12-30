"""Treat a session's WAV files as one long signal, addressed by absolute sample number."""
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

SAMPLE_RATE_HZ = 48_000
N_CHANNELS = 2


def list_session(session_dir):
    """Table with one row per file: path, start_sample, stop_sample (absolute, half-open).

    Assumes no samples were lost between files; headers cannot tell us.
    """
    # the pattern skips combined_audio.wav, which old scripts wrote beside the recordings
    paths = sorted(Path(session_dir).glob("recording_*.wav"))
    if not paths:
        raise FileNotFoundError(f"no recording_*.wav in {session_dir}")

    # a missing file would silently shift every later timestamp
    numbers = [int(path.stem.split("-")[-1]) for path in paths]
    if numbers != list(range(numbers[0], numbers[0] + len(paths))):
        raise ValueError(f"file numbers are not consecutive: {numbers}")

    lengths_samples = []
    for path in paths:
        info = sf.info(path)
        if (info.samplerate, info.channels) != (SAMPLE_RATE_HZ, N_CHANNELS):
            raise ValueError(f"{path}: {info.samplerate} Hz, {info.channels} channels")
        lengths_samples.append(info.frames)

    stops = np.cumsum(lengths_samples)
    return pd.DataFrame({"path": paths, "start_sample": stops - lengths_samples, "stop_sample": stops})


def read_samples(files, start_sample, stop_sample, channel):
    """One channel over the absolute range [start_sample, stop_sample), across file joins.

    Returns (stop_sample - start_sample,) float32.
    """
    session_stop = files.stop_sample.iloc[-1]
    if not 0 <= start_sample < stop_sample <= session_stop:
        raise ValueError(f"[{start_sample}, {stop_sample}) is outside [0, {session_stop})")

    pieces = []
    for file in files.itertuples():
        start = max(start_sample, file.start_sample)
        stop = min(stop_sample, file.stop_sample)
        if start < stop:
            with sf.SoundFile(file.path) as wav:
                wav.seek(start - file.start_sample)
                piece = wav.read(stop - start, dtype="float32")  # (n, channels)
            if len(piece) != stop - start:
                raise IOError(f"{file.path}: read {len(piece)} of {stop - start} samples")
            pieces.append(piece[:, channel])
    return np.concatenate(pieces)


def iter_chunks(files, chunk_samples, margin_samples, channel):
    """Yield (samples, read_start, core_start, core_stop); positions are absolute.

    Cores [core_start, core_stop) tile the session. samples starts at read_start and also
    holds up to margin_samples on each side, so filter edge effects can be trimmed with
    filtered[core_start - read_start : core_stop - read_start].
    """
    session_stop = files.stop_sample.iloc[-1]
    for core_start in range(0, session_stop, chunk_samples):
        core_stop = min(core_start + chunk_samples, session_stop)
        read_start = max(core_start - margin_samples, 0)
        read_stop = min(core_stop + margin_samples, session_stop)
        yield read_samples(files, read_start, read_stop, channel), read_start, core_start, core_stop
