# weights/: released model weights

The weight files are not in git; they are attached to the
[GitHub release v1.0](https://github.com/mwaltermann-code/MC-Microscopy-Fill_the_Gap/releases/tag/v1.0).
Download them into this folder, from the repository root:

```bash
URL=https://github.com/mwaltermann-code/MC-Microscopy-Fill_the_Gap/releases/download/v1.0
mkdir -p weights/unet_w64_2080/checkpoints weights/edm_w64_mask60_90
curl -L -o weights/unet_w64_2080/checkpoints/last.pt $URL/unet_w64_2080_last.pt
curl -L -o weights/edm_w64_mask60_90/best.pt $URL/edm_w64_mask60_90_best.pt
(cd weights && sha256sum -c SHA256SUMS)
```

| File | Model | Size | Content |
|---|---|---|---|
| `unet_w64_2080/checkpoints/last.pt` | U-Net, epoch 150, 19.6 M parameters | 78 MB | model weights without optimizer state |
| `edm_w64_mask60_90/best.pt` | diffusion model, update 28000, 12.96 M parameters | 52 MB | EMA weights and model config |

`unet_w64_2080/` is laid out like a training run (`config.yaml` next to `checkpoints/`), so it
is passed as `--run weights/unet_w64_2080` to `evaluation.predict` and
`evaluation.export_phase1`, and as `model.run` in the scan configs. The diffusion file is
passed as `--checkpoint weights/edm_w64_mask60_90/best.pt` to `models.diffusion.infer`.
Sizes, checksums and parameter counts: `results/weights.json`.
