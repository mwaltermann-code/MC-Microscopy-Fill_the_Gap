# F5_scan_panel

One frame of the test sequence in the scan-loop simulation at 75 of 200
rows (repeat 0). Top: rows the rule scanned in this frame (grey = not scanned); bottom: the model's
reconstruction from those rows. The std-guided rule places half its rows on a shifting grid
and the rest where the model's std (decayed after each scan) is highest. PSNR on the
unscanned rows of this frame only; averages over all frames are in F4.

Made by `scripts/make_figures.py` (`python -m scripts.make_figures --only F5`) from:

- `results/scanning/unet_test/panel.npz`
- `results/scanning/edm_test/panel.npz`
