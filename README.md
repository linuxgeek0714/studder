# studder

A Python DSP toolset for chopped-and-screwed vocal effects, beat-grid synchronized cuts, batch DAW renders, and watch-folder automation.

## Features
- **DJ & Vocal DSP (`scratch_lab.py`):** Curved turntable speed-warping (`vocal_scrub`), asymmetric rhythmic gating (`hook_chop`), and short 1-hit sample accents (`vinyl_cue`).
- **Intensity & Tempo Control:** Scale trigger probability, cooldowns, and double-hits with `SCRATCH_INTENSITY` (`0.0`–`1.0`), optionally snap cuts and cooldowns to beat subdivisions with `SOURCE_BPM`, and shift output tempo with `TARGET_BPM`.
- **DAW Batch Presets:** Generate `sparse`, `balanced`, and `heavy` variations into `output/` with `--batch`.
- **Watch-Folder Automation (`watch_studder.py`):** Automatically batch-render `.wav` drops placed in `sample_drop/` or updates made to `vinyl_samples/`.

## Quick Start
```bash
# Single batch render
python3 scratch_lab.py --input doomsday.wav --batch

# Watch folder for automatic batch renders
python3 watch_studder.py
```
