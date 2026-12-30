"""Check that chunked loading reproduces the test session exactly, then plot it."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf

sys.path.insert(0, "pipeline")
from loading import SAMPLE_RATE_HZ, iter_chunks, list_session

files = list_session("data/synthetic")
expected = np.concatenate([sf.read(path, dtype="float32")[0] for path in files.path])

# 7 s chunks do not line up with the file joins and leave a short last chunk
for channel in (0, 1):
    cores = []
    for samples, read_start, core_start, core_stop in iter_chunks(files, 7 * SAMPLE_RATE_HZ, 4800, channel):
        assert np.array_equal(samples, expected[read_start:read_start + len(samples), channel])
        cores.append(samples[core_start - read_start:core_stop - read_start])
    assert np.array_equal(np.concatenate(cores), expected[:, channel])
print("loader matches the files sample for sample")

calls = pd.read_csv("data/synthetic/call_times.csv")
plt.figure(figsize=(14, 4))
plt.specgram(expected[:, 0], NFFT=1024, noverlap=512, Fs=SAMPLE_RATE_HZ, vmin=-130, vmax=-50)
plt.hlines([15_000] * len(calls), calls.start_sample / SAMPLE_RATE_HZ, calls.stop_sample / SAMPLE_RATE_HZ, "red", lw=4, label="known calls")
for join in files.start_sample[1:]:
    plt.axvline(join / SAMPLE_RATE_HZ, color="white", ls="--")
plt.ylim(0, 16_000)
plt.xlabel("time (s)")
plt.ylabel("frequency (Hz)")
plt.title("Test session, left channel (dashed: file joins)")
plt.legend(loc="lower right")
plt.tight_layout()
Path("results").mkdir(exist_ok=True)
plt.savefig("results/loading_check.png", dpi=100)
