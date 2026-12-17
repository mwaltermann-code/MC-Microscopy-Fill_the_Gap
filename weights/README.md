# weights/: released model weights

The weight files are part of the repository. To check them, from the repository root:

```bash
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
