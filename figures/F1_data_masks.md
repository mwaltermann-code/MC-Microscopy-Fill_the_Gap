# F1_data_masks

Data and mask types. Top: one SICM test scan (026.gwy (2).tiff, 200 x 300 px) and
the three benchmark mask patterns at 60 % missing (benchmark v2). Middle:
three U-Net training masks (target coverage 20-80 %, 1-3 combined damage types incl. lines,
blobs and lakes). Bottom: three diffusion training masks (one pattern, 60-90 %). Masks drawn
with the training code, seeds 0-2.

Made by `scripts/make_figures.py` (`python -m scripts.make_figures --only F1`) from:

- `results/examples/examples.npz`
- `results/examples/examples.json`
