# Phase 1 v2.0
From the extracted package root install requirements-phase1.txt and follow PHASE1_BENCHMARK.md.
Run `python -m src.generate_phase1_dataset --verify-only` first.
Use scarred/<split>/manifest.csv inside dataset/phase1_v2. Resolve output and mask relative to that CSV and source under clean/<split>.
Nonzero mask means missing. Divide image by 65535. Save observed pixels unchanged.
Run `python -m src.evaluate_phase1 --baseline --split validation --output demo` for an independent example.
Replace the baseline with your model and submit one uint16 TIFF per output stem. Keep ground truth out of inference.
