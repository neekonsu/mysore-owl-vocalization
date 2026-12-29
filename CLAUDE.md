# Owl vocalization analysis
Find owl calls in long nest-box recordings, then group them by type.

## Data
- Stereo 48 kHz 32-bit WAV, ~2 GB per file, ~24 h per session. Never load a whole session.
- Sorted filenames are chronological. File lengths vary.
- Calls may cross file and chunk boundaries. Never split or drop them silently.
- Recordings are read-only. Do not average L/R (comb filtering).

## Code
- Write the simplest code a careful scientist would write by hand.
- Small plain functions, one per analysis step. No classes, wrappers or configs unless asked.
- Prefer numpy/scipy/sklearn over custom code.
- Put units in names (`_hz`, `_ms`, `_samples`). Docstrings give array shapes.
- Ranges are half-open; state whether chunk-relative or absolute.
- Comment on why, not what. Fail loudly; no fallbacks or broad try/except.
- Do not read, import or imitate `old/` unless asked.

## Science
- Propose bands, thresholds, features and cluster counts with a reason, then ask.
- Never tune toward an expected cluster count. "No clear clusters" is valid.
- Check clusters across seeds and without UMAP, not only by scores in the embedding.
- Keep labels aligned to call IDs, especially after shuffling.
- Save parameters with cached results; recompute if they differ.

## Workflow
- One step at a time: short plan, then a small diff.
- Test on synthetic audio with known call times, then plot a real excerpt.
