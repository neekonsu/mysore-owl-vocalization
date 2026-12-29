""" Owl Vocalization Preprocessing
The following script performs preprocessing on owl vocalization recordings.
Inputs:
    -   (audio): vocalization audio recording directory
        -> Contract: .wav files sorted lexographically <=> chronologically
        -> Contract: .wav files storing 48ksps
        -> Contract: .wav files spanning 268,435,455 frames
        -> Contract: .wav files storing 32 bit audio
        -> Contract: .wav files storing 2-channel audio
    -   (config): configuration object, option settings for all preprocessing
Outputs:
    -   (dataframe): TODO: finish writing contract
"""
__author__ = "Neekon Saadat"
__version__ = "0.0.1"
__maintainer__ = "Neekon Saadat"
__email__ = "nsaadat1@jh.edu"
__status__ = "proto"

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

# Functional Breakdown of Preprocessing
# File Input
# # IO of the preprocessing scripts will be pipe-in pipe-out for simplicity.
# # A caller script that iterates the input files and sets the output filestructure will call preprocessing.
# # This keeps the role of preprocessing atomic.
#
# Preprocessing Operations
# # TODO: finish writing program structure comments

# TODO: find reference literature on owl call or bird call to set band; plot spectrogram and check that it makes sense; use statistical information test to find conservative frequency bounds where higher frequencies don't yield benefit.

# TODO: measure the combing effect due to L/R mixing

# TODO: compare standard deviation vs SNR based thresholding

# TODO: compare exisitng hysteresis state machine vs learned hysteresis markov model

# TODO: Compare file size between bandpassed and binned signal or nyquist limited bandwidth

# TODO: Verify required chunk padding for 4th-order butterworth forw/rev

# Function prototypes

# Chunk server: take the long-form input, return an iterator that provides chunk i of the input per channel, taking the long input and chunk size as parameters
def chunk_server(input_ndarray, chunk_samples, channel_index=0):
    """Serve mono chunks of one channel from a (samples, channels) ndarray.

    Each yielded chunk covers the sample slice [chunk_start_index, chunk_start_index + chunk_samples).
    Last chunk may be shorter. Default serves the first channel.

    The iterator returns (chunk_start_index, chunk):
        chunk_start_index:  absolute sample index where the chunk begins
        chunk:        (n,) mono view into input_ndarray
    Returns (iterator, chunk_samples, channel_index).
    """
    def _iter():
        total_samples = input_ndarray.shape[0]
        # step through samples in chunk-sized strides; chunk_start_index is absolute, pass downstream for indexing
        for chunk_start_index in range(0, total_samples, chunk_samples):
            # slice past the end is fine, numpy clips overflow, so last chunk is the remainder
            yield chunk_start_index, input_ndarray[chunk_start_index:chunk_start_index + chunk_samples, channel_index] 

    # generator is lazy, nothing read until caller iterates
    return _iter(), chunk_samples, channel_index


# Bandpass: zero-phase Butterworth bandpass on a mono chunk
def bandpass(chunk_unfiltered, filter_order, f0_hz, f1_hz, sample_rate_hz):
    """Zero-phase Butterworth bandpass of a mono chunk.

    chunk_unfiltered: (n,) mono ndarray
    filter_order:     Butterworth order N; forward-backward doubles effective order to 2N
    f0_hz, f1_hz:     lower / upper cutoff [Hz], 0 < f0_hz < f1_hz < sample_rate_hz / 2
    sample_rate_hz:   sampling rate [Hz]
    Returns chunk_filtered: (n,) float64 ndarray, new array (input untouched).
    """
    # sos avoids float rounding blowup at high order / narrow band
    sos = butter(filter_order, [f0_hz, f1_hz], btype="bandpass", fs=sample_rate_hz, output="sos")
    # check edge transients at chunk boundaries, see padding TODO
    chunk_filtered = sosfiltfilt(sos, chunk_unfiltered) # NOTE: forw/rev filtering squares response, zeros phase contribution; response at corner freqs is -6dB not -3dB
    return chunk_filtered

# TODO: hand label or index existing labeled calls and plot statistics of noise regions for justified thresholds
# TODO: reimplement using RMS power in dB and use relative dB as threshold around local noise floor; learn noisefloor stats from data; use 2-state HMM in the place of bespoke hysteresis FSM
# Failure here can only lead to wrongful admission of noise or wrongful omission of calls. On the large dataset, impact is low. For clustering, implact is low unless the class of missed calls is consistent and meaningful. Requires inspection of exclusion region.
# Mean Squared Power: non-overlapping
def window_power(chunk_filtered, window_samples, smooth_windows=1):
    """Mean power per non-overlapping window of a mono chunk, optionally smoothed.

    chunk_filtered: (n,) mono ndarray
    window_samples: W, window length [samples]; also the hop
    smooth_windows: K, centered moving mean over K windows; 1 = none. Old pipeline: W=240 (5 ms), K=5 gives 25 ms window, 5 ms hop
    Returns chunk_power: (M,) ndarray, M = n // W, units amplitude^2.
    """
    # drop trailing partial window, keeps every value an average over exactly W samples
    n_windows = len(chunk_filtered) // window_samples
    # reshape to (M, W), one row per window, no copy if contiguous
    windowed = chunk_filtered[:n_windows * window_samples].reshape(n_windows, window_samples)
    # power not energy, so mean not sum
    chunk_power = np.mean(windowed ** 2, axis=1)
    # parity w/ old rms_envelope: centered K-window smoothing, mean not sum, stays power, no sqrt round trip
    # "same" zero-pads, so first/last K//2 values biased low, matches old logic
    if smooth_windows > 1:
        chunk_power = np.convolve(chunk_power, np.ones(smooth_windows) / smooth_windows, mode="same")
    # TODO: compare, old zero-pads trailing partial window and keeps it, here dropped
    return chunk_power

# Segment by Standard Deviation, TODO: reimplement using log scale/dB and local noise floor instead of chunk-wide; chunk-wide sufficient for now but fragile.
# Reimplemented without separate baseline pooling given empirically consistent noise floor.
def segment_by_std(chunk_power, threshold_low_stds, threshold_high_stds):
    """Index ranges where chunk_power is below the low threshold / above the high threshold.

    Thresholds are mu + k * sigma, mu and sigma over the whole chunk_power.
    chunk_power:         (M,) mean power per window, amplitude^2
    threshold_low_stds:  k_lo, low threshold in stds from mean (may be negative)
    threshold_high_stds: k_hi, high threshold in stds from mean
    Returns (ranges_low, ranges_high): each a list of (start, end) tuples, window indices, half-open [start, end).
        Window index k maps to chunk sample k * window_samples.
    """
    # whole-chunk stats, calls included, so sigma inflated by calls, thresholds conservative
    mu = np.mean(chunk_power)
    sigma = np.std(chunk_power)
    # TODO: compare, old opens on >= th_hi, here > ; only differs at exact equality
    masks =(chunk_power <= mu + threshold_low_stds * sigma,
             chunk_power > mu + threshold_high_stds * sigma)
    ranges = ([], [])
    for mask, out in zip(masks, ranges):
        # pad False both ends so every run has a rising (+1) and falling (-1) edge
        edges = np.diff(np.concatenate(([False], mask, [False])).astype(np.int8))
        starts = np.flatnonzero(edges == 1)
        ends = np.flatnonzero(edges == -1)
        out.extend(zip(starts.tolist(), ends.tolist()))
    ranges_low, ranges_high = ranges
    return ranges_low, ranges_high


# Hysteresis: open on high, close on low, TODO: reimplement using mixed ADSR+HMM for more robust segmentation + learned envelopes from the start
def hysteresis(chunk_power, ranges_low, ranges_high, close_windows=6):
    """Hysteresis segmentation from threshold ranges.

    Open at the start of a high range; close at the start of the next low range
    lasting >= close_windows windows (hangover). Open segment at chunk end closes at M.
    chunk_power:   (M,) mean power per window; only its length is used
    ranges_low:    [(start, end)] below-low-threshold ranges, ascending, half-open
    ranges_high:   [(start, end)] above-high-threshold ranges, ascending, half-open
    close_windows: min low-run length [windows] to close; old pipeline 6 (30 ms / 5 ms)
    Returns frame_indices: [(start, end)] window indices, half-open [start, end), non-overlapping.
    """
    # TODO: compare, old stores inclusive end L-1 (last frame before low run), here exclusive L;
    #   frame to sample step: (end-1)*hop + hangover for parity, or end*hop (+5 ms) deliberately
    # TODO: compare, old drops e-s < min_frames BEFORE merge, so short fragments lost even if mergeable;
    #   inclusive end means true min length min_frames+1. Decide order when writing drop/merge
    n_windows = len(chunk_power)
    frame_indices = []
    j = 0          # pointer into ranges_low, only moves forward
    seg_end = 0    # end of last segment; high ranges before this are already inside it
    for high_start, _ in ranges_high:
        if high_start < seg_end:
            continue
        # skip low runs before the open, or too short to close (in-call dips)
        while j < len(ranges_low) and (ranges_low[j][0] < high_start
                                       or ranges_low[j][1] - ranges_low[j][0] < close_windows):
            j += 1
        # no qualifying low run left, segment runs to chunk end
        seg_end = ranges_low[j][0] if j < len(ranges_low) else n_windows
        frame_indices.append((high_start, seg_end))
    return frame_indices

# Dropping the pruning section in my pipeline as it makes more sense to cull putative calls at the clustering/feature generation stage.
# Passing through short transients also presents an opportunity to build a dataset on the exclusion class not related to baseline noise to train a classifier for better segmentation in the future.


# Copy ranges: pull raw signal for each detected range
def copy_ranges(frame_indices, chunk, chunk_start_index, window_samples):
    """Raw (unfiltered) signal for each detected range of one chunk, keyed by chunk + sample range.

    frame_indices:     [(start, end)] window indices of chunk_power, half-open, from hysteresis
    chunk:             (n,) raw mono chunk from chunk_server
    chunk_start_index: absolute sample index of the chunk start, from chunk_server
    window_samples:    W used in window_power; window k covers chunk samples [k*W, (k+1)*W)
    Returns calls: pd.Series of (n_r,) ndarray copies,
        MultiIndex (chunk_start_index, start_sample, end_sample), samples chunk-relative, half-open.
        Absolute sample = chunk_start_index + chunk-relative sample.
    """
    keys = []
    values = []
    for start, end in frame_indices:
        # window index to chunk sample; filtering is zero phase so filtered and raw timelines line up
        start_sample = start * window_samples
        end_sample = end * window_samples
        keys.append((chunk_start_index, start_sample, end_sample))
        # copy not view, detaches from input so memmap / big array can be released by caller
        values.append(np.array(chunk[start_sample:end_sample]))
    # from_arrays not from_tuples, from_tuples fails on an empty chunk (no calls)
    index = pd.MultiIndex.from_arrays([[k[i] for k in keys] for i in range(3)],
                                      names=["chunk_start_index", "start_sample", "end_sample"])
    # dtype object, each entry is a variable length array
    calls = pd.Series(values, index=index, dtype=object, name="samples")
    # TODO: compare, old pads preroll (30 ms) before and hangover (30 ms) after, clipped to chunk; none here
    # TODO: compare, old end uses inclusive last frame, (end-1)*W + hangover; here end*W
    return calls
