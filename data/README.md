# data/: dataset, damage masks, loaders

| File | Purpose |
|---|---|
| `download.py` | downloads `Images.zip` of Zenodo record 24306933, checks MD5 and SHA-256, unpacks it to `downloads/` and runs `create_dataset.py` |
| `create_dataset.py` | clean train/val/test splits by acquisition group (no source file in two splits), `split_manifest.csv`, and the fixed masked val/test sets |
| `scar.py` | damage generator of the challenge starter kit (copied unchanged, MIT, Kalinin Group) |
| `mask_sampler.py` | masks with a target share of missing pixels, built from the mask methods of `scar.py` (U-Net training) |
| `data_pipeline.py` | PyTorch datasets for both models: on-the-fly damage, fixed manifests, controlled masks |

## Build the dataset

```bash
python -m data.download          # writes downloads/ and dataset/ (both git-ignored)
```

Result: 517 height maps of 200 x 300 pixels, split into 413 training, 52 validation and 52 test
images (`dataset/clean/{train,val,test}`); fixed masked sets with 5-50 % missing pixels in
`dataset/scarred/{val,test}` (with `manifest.csv`); the split of every source file in
`dataset/split_manifest.csv`. Steps whose output exists are skipped.

The scan simulation reads two frame sequences from `split_manifest.csv`: `date:2020-06-04`
(test, 43 frames) and `date:2020-06-16` (validation, 44 frames).

Masks: a nonzero mask value means *missing*. Images are uint16 and divided by 65535 in the
loaders.
