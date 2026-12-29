The following document is a note taking doc on the old scripts in vocalization.
## Folder: scripts
### audioFromVideo
Uses yt_dlp to download the audio from a youtube video to ./audios/.
### concatAudios
Uses np and soundfile to iterate through audio files in a specified folder (default being ./audio/), read contained data to an np object, then concatenate the np objects, and finally write the concatenated batch audio to a single file (combined_audio.wav).


### frequencyAnalysis
#### get_high_pass_filter: 
return scipy butterworth HPF using the passed cutoff frequency normalized to a half the sampling rate (Nyquist).

#### band_stop_filter: 
same logic as get_high_pass_filter except it instantiates a 4th order butterworth HPF. The filter is applied to signal y through filtfilt, which passes forward and backward to cancel accumulated delay/phase shift (and has side effect of doubling the apparent steepness of the filter)

#### produce_spectrogram: 
retain the first dur seconds of the input audio sample, run STFT, plot from 512Hz to Nyquist Limit, color range by Vmin/Vmax, and additionally run CWT with complex Morlet at scales 1-63 and plot both magnitude vs wavelet scale over time and frequency with the greatest magnitude at each timepoint from 512Hz to 10kHz.

#### filter_response_plots:
Intantiate high pass filter from get_high_pass_filter, convert a/b coeffciients to complex value pairs w/h and plot signal y's magnitude and phase with the filter applied.

#### detect_energy_peaks: (ENERGY DOMAIN) (MARKED FOR REVIEW)
Collapse the spectrogram to a 1D energy-over-time trace (sum of STFT magnitudes over frequency; for wavelet=True the passed 1D wavelet power is used directly), run find_peaks with height/distance, and keep only peaks with energy between amp_min and amp_max. Baseline = samples below the median between consecutive peaks; amp_threshold = baseline mean + 3 std. Each peak is walked left and right until energy falls below amp_threshold to give a (start, end) time in seconds. Plots energy with peaks and shaded intervals, returns the list of time segments and energy_over_time.

#### decompose_freq: (HOP SELECTION?)
Trim to the first dur seconds, run STFT (hop 1024), call detect_energy_peaks, then slice the STFT magnitude columns for each detected time segment. If get_avg, average each slice over time into one spectrum (and plot); otherwise keep the full spectrogram slice. Returns a list of dicts (spectrum, start_time, end_time, file_name) and the frequency axis.

#### process_audio_and_extract_segments:
Per-file entry point: load audio with librosa, apply band_stop_filter at 900Hz, pass to decompose_freq.

#### block: batch extraction
Loops over the 16 lab recordings (recording_20240927_204919-01 to -16.wav), extracts segments from each, and pickles all_segments / all_frequencies. Extraction is commented out; current state loads all_segments.pkl.

#### generate_pairs:
Return all 2-combinations of range(n), used to enumerate PCA component pairs.
##### Questions:
- Why are the 2-combinations needed to enumerate PCA pairs?

#### perform_pca_on_segments:
Fit PCA with n_components directly on the stacked spectra, print explained variance ratio, return the transformed data and the PCA object.

#### plot_pca_results:
Scatter plot six fixed pairs of PCA components (1v2, 2v3, 3v4, 1v3, 1v4, 2v4) in a 2x3 subplot grid.

#### block: load segments + PCA
Load all_segments.pkl, stack each segment's spectrum into an array, run PCA (4 components) and plot.

#### process_time_frames:
Flatten each segment's spectrogram into individual time-frame vectors, keeping signal_indices that record which segment each frame came from.

#### cluster_time_frames:
Standardize the frames and spectral cluster them (nearest_neighbors affinity) to get a label per frame.

#### reconstruct_signals:
Regroup the frame labels by source segment, giving each segment a sequence of frame-cluster labels.

#### secondary_clustering:
Pad the per-segment label sequences to uniform length, standardize, and spectral cluster again to group segments by their frame-label sequences. The full two-level frame workflow is commented out.
- categorical signals should be one hot encoded, current implementation attributes arbitrary relative value to labels.
- padding breaks sequence alignment for sequences of different lengths. Look into temporal rescaling techniques that can be used here. Even rescaling will not be perfect, but should be enough of an improvement for initial clustering/exploration.

#### block: duration and resolution histograms
Histogram of segment durations (30 bins) and of the minimum frequency spacing per file.

#### run_kmeans_full:
Run KMeans on the stacked spectra, write the cluster label into each segment dict, and print file/start/end/cluster for each segment.
- enforces spherical clusters

#### group_segments_by_cluster:
Turn the per-segment cluster labels into a list of segment lists, one per cluster.

#### concatenate_audio_snippets:
For a list of segments, cut each from its source wav with pydub using start/end time, and join the snippets separated by silence_duration (750 ms) of silence.

#### save_combined_audio:
Export a pydub AudioSegment to a wav at output_path.

#### combine_audio:
Wrapper that groups segments by cluster, intended to write one concatenated wav per cluster (suffix tags the filename).

#### compute_cluster_averages_and_deltas:
For each cluster, compute the mean spectrum and each member's difference (delta) from it. Stores the delta in each segment dict and returns the averages and deltas per cluster.

#### plot_cluster_spectra_with_average:
For each cluster, plot every member spectrum (average + delta) in translucent blue with the cluster average in red.

#### compute_std_per_frequency_in_clusters:
Std of the deltas at each frequency bin for each cluster; prints and returns them.

#### calculate_total_variance:
Cluster quality metric: sum of per-bin variance of deltas within each cluster, averaged over all points weighted by cluster size.

#### plot_pca_clusters:
Same six-pair PCA component scatter as plot_pca_results but colored by cluster label.

#### plot_explained_variance:
Fit PCA with n_components, plot per-component explained variance as bars and cumulative as a step line, return the cumulative values.

#### perform_pca_and_kmeans:
Optionally reduce spectra with PCA, run KMeans, then relabel clusters in descending order of size. Writes labels into the segment dicts and returns transformed data, labels, and the PCA object.

#### block: kmeans runs
Run perform_pca_and_kmeans with 38 components (~90% variance), 13 components (~80%), and no PCA; combine_audio for each; for the no-PCA run also compute cluster averages, plot them, and compute per-bin std.

#### compare_clusters:
For each cluster index, compare the sets of point indices from two label arrays and print which are common and which are unique to each.

#### perform_pca_and_dbscan:
Same as perform_pca_and_kmeans but with DBSCAN (eps, min_samples). Labels are reordered by cluster size, and the number of non-noise clusters is returned.

#### extract_broad_features:
Per segment, compute coarse features from its spectrum: range (max-min), mean, and sum. Returns array containing frequency range, average frequency, and energy
- Confirm sum of spectrum as measure of energy
- These features have low information

#### hierarchical_clustering:
Standardize features, build a linkage tree (ward by default), and cut it at distance_threshold with fcluster. Returns labels and linkage matrix.
- Standard scaler on features
- labels from fcluster are sequential positive integers 1+; make sure labels are not inputs downstream where one hot is needed


#### two_step_hierarchical_clustering:
First cluster segments on the broad features with a coarse distance threshold, then cluster the full spectra inside each coarse cluster with a finer threshold. Sub-cluster labels are offset to be globally unique.
- detailed cluster labeling

#### perform_hierarchical_clustering:
Standardize spectra, build linkage, optionally plot the dendrogram with a threshold line, cut at distance_threshold, and write 0-indexed labels into the segment dicts.
#### block: hierarchical runs
Generic ward clustering at threshold 250 and two-step at 300/75, each followed by cluster averages, plots, and per-bin std.
#### filter_segments:
Split segments into kept and discarded based on whether their cluster has at least min_cluster_size members.
#### compute_normalized_cut:
For each cluster, cut (affinity weight to other clusters) divided by association (total affinity of the cluster); summed across clusters.
#### compute_modularity:
Build a networkx graph from the affinity matrix and compute modularity of the label-defined communities.
#### perform_spectral_clustering:
Standardize spectra, run SpectralClustering with the given affinity (default nearest_neighbors), write labels into the segment dicts, return labels. Affinity matrix, PCA, and plotting variants are commented out.
#### calculate_silhouette_score:
Silhouette score of labels on the stacked spectra (euclidean).
#### evaluate_cost:
Run hierarchical clustering at a distance threshold, compute total variance, and add a penalty proportional to number of clusters (cost = variance + penalty_weight * n_clusters). Intended for sweeping thresholds.
#### block: cluster count sweeps
Commented-out loops that sweep the distance threshold (hierarchical) and n_clusters (spectral) against the cost function.
#### block: Isomap + spectral
Reduce spectra with Isomap (10 neighbors, 10 components), spectral cluster the embedding into 10 clusters, then plot cluster averages.
#### compute_gap_statistic:
Wrapper around optimalK.OptimalK to compute the gap statistic over 1..max_clusters.
#### plot_elbow_spectral:
Spectral cluster for k in 2..max_clusters and plot silhouette score against k.
#### block: random sample
Sample 200 random segments, pickle them (loaded if the pickle already exists), for building a manually labeled subset.
#### plot_segments_in_grid:
Plot each sample segment's spectrum in a grid of small subplots for visual inspection.
#### block: manual ground truth
Hand-assigned cluster membership lists for the sampled segments (7 groups), converted to 0-indexed and stored in cluster_to_segments.
#### visualize_affinity_matrix:
Compute an RBF-kernel affinity matrix on the data and show it as a heatmap.
#### perform_spectral_clustering_with_gamma:
Spectral clustering on a precomputed kNN affinity matrix (RBF version commented out), writes labels into segments, prints and returns silhouette score.
#### block: spectral n_clusters sweep
For n_clusters in a range, spectral cluster and compute normalized cut, modularity, and Davies-Bouldin index; plot each against n_clusters.
#### split_audio:
Split an audio file at split_time seconds and export the two halves as wavs.
#### process_audio_and_extract_segments_wavelet:
Wavelet counterpart of process_audio_and_extract_segments: load, apply band_stop_filter at 900Hz, call decompose_wavelet_chunked.
#### decompose_wavelet_chunked:
Run a DWT (db4, periodization) on the whole signal, square coefficients to get power per level, interpolate each level to signal length and sum into one total-power trace, then call detect_energy_peaks with wavelet=True. Returns segment dicts with mean power as the spectrum. Chunking is disabled.
#### process_individual_snippets_with_wavelet:
For each stored segment, reload its source file, cut the snippet by start/end time, run a DWT, and store coefficients and per-level power.
#### block: wavelet power per level
Load pickled wavelet segments and plot average power per level against level center frequency (Nyquist halved per level) for the first 10 segments.

### nullDistributionSpecific (IGNORE FOR NOW)
Tests whether the clustering structure found in the segment spectra is distinguishable from clustering on shuffled data, using adjusted Rand index (ARI) null distributions. Works on pickled FFT segments.
#### interpolate_fft_magnitudes:
For each segment, cubic-interpolate its FFT magnitude onto a shared frequency grid (zero outside range) and store as interpolated_fft_magnitude.
#### block: load FFT segments
Load processed_random_segments_FFT.pkl, drop negative frequencies, build the common frequency grid from the finest delta f and min/max frequency across segments, then interpolate.
#### spectral_clustering_workflow (first version):
Stack interpolated FFT magnitudes (or flattened padded DWT power levels), standardize, spectral cluster (nearest_neighbors), write labels into segments, and group segments into a dict by cluster. Returns the clusters and the fitted affinity matrix.
#### are_matrices_permutations_eigen:
Check two square matrices have the same shape and the same sorted eigenvalues.
#### compute_null_distribution_sc:
Cluster the real segments to get an observed ARI (against ground_truth if given, else against itself), then repeat num_iterations times: shuffle magnitudes, recluster, and compute ARI against the same reference. Returns null scores, observed score, and affinity matrices.
#### get_cluster_labels:
Flatten a clusters dict into a single list of labels.
#### visualize_null_distribution:
Histogram of null ARI scores with a dashed line at the observed score.
#### shuffle_magnitude_values:
Deep copy the segments and randomly permute each segment's interpolated magnitudes across frequency.
#### block: null sweep (spectral)
Run the null distribution for n_clusters 2 to 19 and plot each.
#### kmeans_clustering_workflow:
Same as spectral_clustering_workflow but with KMeans; returns clusters and the fitted model.
#### compute_null_distribution_kmeans:
Same null distribution logic as compute_null_distribution_sc but using the KMeans workflow. get_cluster_labels, visualize_null_distribution, and shuffle_magnitude_values are redefined here.
#### block: null sweep (kmeans)
Same n_clusters 2 to 19 sweep using the KMeans null distribution.
#### compute_affinity_matrix:
Build a kNN graph (n_neighbors=10, including self) as a dense matrix and symmetrize it.
#### spectral_clustering_workflow (second version):
Same as the first but computes the affinity matrix manually with compute_affinity_matrix and feeds it to SpectralClustering as precomputed.
#### shuffle_segments:
Deep copy the segment list and shuffle the order with a seeded generator.
#### are_matrices_permutations_graph:
Check two matrices are permutations of each other by testing graph isomorphism with networkx.
#### run_permutation_experiment:
Cluster segments in original order and in num_permutations shuffled orders; for each, check whether the affinity matrices match (eigenvalue test) and compute ARI between the label sets. Plots ARI per permutation and prints the average.
#### block: permutation run
Run run_permutation_experiment with 7 clusters and 100 permutations.
#### block: toy affinity matrices
Three hand-written 3x3 affinity matrices (a1, a2, a3) that are row/column permutations of each other, run through the eigenvalue check.
#### get_D_L:
Degree matrix D and graph Laplacian L = D - W from an affinity matrix.
#### smallest_k_eigen:
Return the k smallest eigenvalues and corresponding eigenvectors of L (scipy eigh). Used on the toy matrices to compare spectra of permuted affinities.

### optimalK (IGNORE FOR NOW)
Vendored copy of the gap-statistic package used to choose the number of KMeans clusters. Imported as optimalK in the notebooks.
#### OptimalK.__init__:
Pick the parallel backend (joblib, multiprocessing, rust, or none), number of jobs, and clusterer (default scipy kmeans2).
#### OptimalK.__call__:
Validate cluster_array, compute gap values for each k through the chosen backend, assemble them into gap_df (gap, gap*, and their diff columns), and return the k with the largest gap.
#### OptimalK.plot_results:
Plot gap, diff, gap*, and diff* against cluster count.
#### OptimalK._calculate_dispersion:
Sum of squared distances between points and their assigned centroid.
#### OptimalK._calculate_gap:
For a given k, cluster n_refs uniform random reference sets spanning the data range and the real data, then gap = mean log reference dispersion - log real dispersion; also computes standard errors and the log-free gap* variant. Returns a GapCalcResult.

### separateWorkflow
Builds the FFT and DWT per-segment representations from the pickled segments, handles unequal segment lengths, and runs null distribution and stability tests on them.
#### band_stop_filter:
Copy of the function from frequencyAnalysis (4th order Butterworth HPF via filtfilt).
#### process_individual_snippets_with_fft:
For each source file, load and filter, then for each stored segment from that file cut the snippet by start/end time and store its FFT magnitude and frequency axis (skips files not found).
#### block: load FFT segments and check resolution
Load processed_segments_fft.pkl, drop negative frequencies, and histogram snippet durations and minimum frequency spacing to show that frequency resolution differs between snippets.
#### verify_frequency_resolution:
Check each segment's frequency spacing is uniform and whether it is the same across segments; returns the list of spacings.
#### block: common frequency grid
Take the finest delta f and the min/max frequency across segments to build common_frequencies.
#### interpolate_fft_magnitudes:
Cubic-interpolate each segment's FFT magnitude onto common_frequencies (zero outside range).
#### block: interpolation checks
Plot original vs interpolated magnitudes, compute RMSE between original and interpolated-back values, and plot the absolute difference to look for artifacts.
#### spectral_clustering_workflow:
Stack interpolated FFT magnitudes (or flattened padded DWT power), standardize, spectral cluster (nearest_neighbors), write labels into segments, and return segments grouped by cluster.
#### compute_null_distribution:
Observed ARI from clustering the real segments (against ground_truth_labels if provided, else itself), then num_iterations of shuffle magnitudes, recluster, and ARI against the same reference. Returns null scores and the observed score.
#### get_cluster_labels / visualize_null_distribution / shuffle_magnitude_values:
Same helpers as in nullDistributionSpecific: flatten clusters to labels, histogram null vs observed, and permute each segment's magnitudes.
#### block: load random subset
Load the 200 random segments and processed_random_segments_FFT.pkl (first 100), drop negative frequencies, and interpolate onto a common grid.
#### process_individual_snippets_with_fft_padding:
Two passes over the files: first find the longest snippet length, then pad each snippet to that length (centered, constant value = snippet mean) before taking the FFT, so all spectra share one frequency resolution.
#### create_padded_fft_magnitude_from_padding:
Copy fft_magnitude from the padded set into the matching segments of the interpolated set as padded_fft_magnitude.
#### plot_multiple_fft_magnitudes:
Plot padded FFT magnitudes and interpolated FFT magnitudes for the first N segments in two figures.
#### plot_padded_and_interpolated_for_each_segment:
One figure per segment overlaying padded and interpolated magnitudes.
#### block: ground truth and null run
Manual cluster lists converted into ground_truth_labels (100 segments, 7 groups), then null distribution at 7 clusters. A follow-up block adds the null mean, 95% CI, z-score, and p-value to the histogram.
#### add_gaussian_noise:
Deep copy segments and add gaussian noise to each interpolated magnitude.
#### stability_analysis:
Cluster the original data, then cluster num_perturbations noisy copies and compute ARI against the original labels.
#### visualize_stability:
Histogram of the stability ARI scores with the mean marked.
#### block: ARI toy example
ARI on two short hand-written label lists.
#### plot_cluster_magnitudes:
For each cluster plot all member padded FFT magnitudes in gray with the average in red.
#### process_individual_snippets_with_wavelet:
Same file-by-file snippet loop as the FFT version but runs a DWT (db4) on each snippet and stores coefficients, power per level, and approximate frequency bands.
#### interpolate_wavelet_power_levels_to_longest:
Linearly interpolate each level's power onto the length of the longest level across all segments.
#### pad_wavelet_power_levels_to_longest:
Pad each level's power to the longest length and add zero levels so every segment has the same number of levels.
#### plot_dwt_powers_raw:
Stack each segment's padded power levels and show as an image (levels on y, time on x) in a 2x5 grid.
#### find_longest_wavelet_segment:
Return the segment containing the longest wavelet level and its length.
#### block: DWT null distribution
Interpolate and pad the DWT segments, plot them, then run compute_null_distribution with source='DWT' against ground truth and plot null histogram with CI, z-score, and p-value.

## Folder: new_scripts
### concatAudios
Uses glob and soundfile to find the .wav files in a folder, print their durations, read the header (sample rate, channels, subtype) from the first one, then stream each file in 1M-frame blocks into a single W64 file (combined_audio.w64) to handle files too large for WAV. Prints total duration at the end.

### library
Shared functions for the new pipeline: detect calls in a long recording, build MFCC sequences, compute DTW distances, cluster, and export results.
#### Config:
Dataclass of parameters: sample rate, bandpass range (2-8kHz), chunk length, RMS window/hop, minimum segment length and merge gap, FFT size/hop, detection sigma multipliers, hangover and preroll.
#### iter_audio_chunks:
Generator that streams a soundfile in chunk_sec-sized chunks, averages channels to mono, and yields the chunk with its starting sample index.
#### bandpass:
Butterworth bandpass (second-order sections) applied forward and backward with sosfiltfilt.
#### rms_envelope:
Pad to a multiple of hop, compute mean-square per hop frame, smooth with a moving sum over the window, and return the square root.
#### detect_segments:
Bandpass, compute the RMS power envelope, find_peaks at the 80th percentile height, and estimate baseline from sub-median values between peaks. Segments start when power exceeds mean + sigma_hi*std and end after the power stays below the low threshold for hangover_ms. Short segments are dropped, close ones merged, and start/end are padded with preroll/hangover and converted to absolute sample indices using chunk_offset.
#### segment_spectro_db:
STFT of a segment, average power over time per frequency bin, return as dB.
#### compute_segment_durations:
Segment lengths in samples converted to seconds or ms.
#### plot_duration_histogram:
Histogram of durations with median and mean lines; optionally saves and/or shows.
#### concat_calls_sorted_by_duration:
Read each segment from the source audio, order by duration (shortest first), and write them into one wav separated by gap_ms of silence.
#### hz_to_mel / mel_to_hz:
Convert between Hz and mel scale.
#### mel_filterbank:
Build a triangular mel filterbank matrix (n_mels x frequency bins) between fmin and fmax.
#### _frame_signal:
Slice a 1D signal into overlapping frames (n_frames x frame_length) using strides.
#### compute_mfcc:
Frame, apply Hann window, take the power spectrum, apply the mel filterbank, log, then DCT. Returns the first n_mfcc coefficients (optionally dropping c0).
#### compute_delta:
First-order regression delta of a (T, D) feature matrix over +/- width frames.
#### compute_delta_delta:
Delta of the delta.
#### stack_mfcc_deltas:
Concatenate mfcc, delta, and delta-delta along the feature axis.
#### dtw_distance:
Dynamic time warping distance between two feature sequences using euclidean frame cost and an optional Sakoe-Chiba band (window or window_ratio). Normalized by the sum of lengths.
#### pairwise_dtw_distance_matrix:
Fill a symmetric N x N matrix with dtw_distance for every pair of sequences.
#### distance_to_affinity_rbf:
Convert a distance matrix to an RBF affinity matrix; sigma defaults to the median nonzero pairwise distance.
#### hierarchical_cluster_from_distance:
Linkage on a precomputed distance matrix, cut into k clusters (maxclust). Returns 0-indexed labels.
#### spectral_cluster_from_affinity:
SpectralClustering with a precomputed affinity matrix and k clusters.
#### hdbscan_cluster_from_distance:
HDBSCAN on a precomputed distance matrix; returns labels (-1 as noise) and membership probabilities.
#### tsne_embed_from_distance:
2D t-SNE of a precomputed distance matrix.
#### umap_embed_from_distance:
UMAP embedding (n_components dims) of a precomputed distance matrix.
#### umap_embed_from_embedding:
UMAP embedding of a feature matrix X.
#### hdbscan_cluster_from_embedding:
HDBSCAN on a feature matrix X; returns labels and probabilities.
#### hierarchical_cluster_from_embedding:
Agglomerative clustering on a feature matrix X into k clusters.
#### embedding_pairwise_distance:
Pairwise distance matrix of an embedding.
#### _normalize_k_values:
Validate the candidate k list and drop duplicates.
#### _evaluate_k_rows:
Score each candidate k by silhouette score minus a penalty that grows linearly with k (penalty_lambda); returns the best k and a row per k (silhouette, penalty, objective, validity).
#### optimize_hierarchical_k_from_embedding / optimize_spectral_k_from_affinity / optimize_kmeans_k_from_embedding:
For each candidate k, cluster with the respective method, score with _evaluate_k_rows, and return the best k, its labels, and the evaluation rows.
#### write_k_selection_report:
Write the k evaluation rows to a CSV.
#### plot_k_selection_curve:
Plot silhouette and penalized objective against k and save as png.
#### save_cluster_snippets:
Group segments by cluster label and, per cluster, read each segment from the source audio and write them (ordered as input or by distance to the cluster center) into one cluster_XXX.wav separated by gap_ms. Optionally writes a per-cluster timeline csv mapping each snippet's source and concatenated positions.
#### write_manifest:
Write a csv of start_sample, end_sample, label for each segment.
#### _call_spectrogram_power:
Bandpass a call and return its STFT power spectrogram.
#### _power_to_db:
Convert power to dB with a floor.
#### _plot_spectrogram_db:
Draw a dB spectrogram on an axis with time/kHz axes limited to the bandpass range.
#### plot_cluster_average_spectrograms:
For each cluster, compute spectrograms of its calls, average power per time frame (only over calls long enough to reach that frame), and save an average spectrogram plus a 2x3 grid of the average and random example calls.
#### plot_cluster_spectra_from_db_vectors:
For each cluster, plot every member's dB spectrum translucently with the mean in black, with shared y-limits across clusters, and save pngs.

### execution_09
Script (run as cells) that uses library.py to detect calls in the combined recording, extract per-call MFCC features, build a DTW distance matrix, embed with UMAP, cluster with several methods, and export results per method.
#### block: paths and config
Set AUDIO_FILE (combined_audio.w64), output folders (cluster_wavs_dtw with plots and validation), the Config, and MFCC/DTW/UMAP parameters. Cache filename for the distance matrix is D_dtw.npy.
#### block: library check
Verify every required function exists in library.py and raise if not.
#### plot_scatter:
2D scatter of an embedding colored by cluster label, with legend naming each cluster wav ("noise" for -1); optionally saves.
#### block: detection and features
Stream the audio in chunks; per chunk bandpass and run detect_segments; for each segment compute MFCC + delta + delta-delta, normalize per segment (z-score per feature), and compute the dB spectrum. Collects all_segs, all_seqs, and SPEC_DB.
#### block: validation outputs
Duration histogram and a wav of all calls concatenated from short to long.
#### block: DTW matrix
Load the cached distance matrix D if its shape matches the number of calls, else compute with pairwise_dtw_distance_matrix (window ratio 0.15) and save.
#### block: pipeline settings
Candidate k range, penalty, k-means settings, per-method toggles for optimized vs manual k, and toggles for running with and without UMAP.
#### _count_clusters / _noise_frac:
Number of clusters excluding noise (-1) and the fraction of points labeled noise.
#### _make_pipeline_dirs:
Create and return the output folders for a pipeline tag (plots, evaluation, one per method).
#### _score_labels_from_distance:
Silhouette score using the precomputed distance matrix; returns (score, is_valid).
#### _optimize_hierarchical_k_from_distance / _optimize_spectral_k_from_distance:
Distance-matrix versions of the library k optimizers: for each candidate k, cluster (hierarchical on D, or spectral on an RBF affinity from D), score by silhouette minus k penalty, and return the best k, labels, and rows.
#### _compute_xy_without_umap:
2D t-SNE of D for plotting when UMAP is not used.
#### _export_method_outputs:
For one method's labels: print cluster sizes, save the scatter plot, write cluster snippet wavs with timelines, write the manifest, and save spectrum profile and average spectrogram plots.
#### _run_pipeline:
Run HDBSCAN (grid over min_cluster_size and min_samples, choosing the lowest noise fraction that gives 3 to 8 clusters), hierarchical, spectral, and k-means (k either optimized or manual, clustering on the UMAP embedding or on D), exporting each through _export_method_outputs.
#### block: run pipelines
If enabled, compute the UMAP embedding of D (30 dims) and a 2D UMAP for plotting, then run the with_umap pipeline; if enabled, run the without_umap pipeline using t-SNE for the 2D view.