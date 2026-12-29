# Owl vocalization analysis

Find barn owl calls in long nest-box recordings, then group them by type.

## Setup

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` lists only what `pipeline/` imports. Add packages as modules need them.

## Layout

- `pipeline/`: current code. `preprocessing.py` splits audio into chunks, filters it and extracts putative calls. It is a prototype with no caller script yet.
- `data/`: recordings (not in git, read-only).
- `results/`: caches, figures and tables (not in git).
- `old/`: two earlier pipelines, kept for reference. Do not import from it. `old/notes.md` describes the code function by function.
