# F4_scan_comparison

Scan-loop simulation on two frame sequences (test: 43 frames, val: 44 frames).
Per frame only N of 200 rows are scanned; the model reconstructs the rest. Masked MSE on the
unscanned rows, mean over frames and 3 repeats, 95 % bootstrap intervals over frames. Each
model is run with three row-selection rules: std-guided (half the rows on a shifting regular
grid, the other half at the rows with the highest decayed std; rule chosen on the val
sequence), regular grid and random rows. Lower is better; log scale.

Made by `scripts/make_figures.py` (`python -m scripts.make_figures --only F4`) from:

- `results/scanning/compare_test/summary.csv`
- `results/scanning/compare_val/summary.csv`
