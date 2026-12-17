# N3_frame_change

Frame-change check (U-Net, 75 rows scanned; median and interquartile range over
frame pairs). Left: rank correlation of the per-row std between a frame and a later frame:
0.92 (test) / 0.91 (val) for neighbouring frames, 0.72-0.74 for frames at least 15 apart, so
the std map of the last frame is a usable guide for the next. Right: next frame's row error
over the current std: 1.5 (test) / 1.9 (val) at lag 1, so the std underestimates the error
of the next frame (1.45-1.9 over the budgets 50/75/100).

Made by `scripts/make_figures.py` (`python -m scripts.make_figures --only N3`) from:

- `results/frame_change/test/summary.json`
- `results/frame_change/val/summary.json`
