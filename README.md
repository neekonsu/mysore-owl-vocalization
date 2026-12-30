# Owl vocalization analysis

Find barn owl calls in long nest-box recordings, then group them by type.

## Setup

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` lists only what `pipeline/` and `tests/` import. Add packages as modules need them.

## Layout

- `pipeline/`: current code. `loading.py` serves a session as one continuous signal. `preprocessing.py` (prototype) filters it and extracts putative calls.
- `tests/`: `make_test_session.py` builds a test session from real call excerpts (needs the local, untracked `old/cluster_wavs/`). `check_loading.py` checks the loader. Run both from the repo root.
- `data/`: recordings (not in git, read-only).
- `results/`: caches, figures and tables (not in git).
- `old/`: two earlier pipelines, kept for reference. Do not import from it. `old/notes.md` describes the code function by function.
