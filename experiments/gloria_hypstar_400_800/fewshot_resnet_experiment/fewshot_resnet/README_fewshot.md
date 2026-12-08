# Run the next HYPSTAR experiment

1. Open `HYPSTAR_fewshot_ResNet.ipynb` using the **same Python
   environment as your successful RF evaluation**.
2. If PyTorch is missing, run `%pip install torch` once in a notebook cell, then
   restart the kernel. Do not upgrade scikit-learn just for this experiment: it
   must match the saved RF bundle.
3. Run from the top. Step 1 checks parent folders and nearby GLORIA folders,
   including an extra ZIP extraction folder. Check the full printed paths. If
   necessary, set `PROJECT_DIR_OVERRIDE` to your working RF project folder.
4. The notebook reads the reviewed audit already saved by Step 13 of the RF
   notebook: `hypstar_transfer_first_steps/V10_QC_policy_evaluation_audit.csv`.
   It also accepts your saved `Chla_provisional_matchups_2023_2025.csv` subset.
   No NetCDF rescan and no rerun of the older RF Sections 11–12 are needed.
   If a file is still missing, Step 4 includes three print commands to run in the
   working RF notebook. Paste their output into the ResNet notebook after Step 1
   to copy the exact paths, then rerun Step 4. Section 13 need not be repeated.
5. Run the remaining cells. They fit the ResNet head on eight events, score the
   same three 2025 events, draw spectral and error plots, and write
   `fewshot_resnet_results/`. Nothing from 2026 is required.

The GLORIA source model has already been pretrained and is included. Retraining
it is optional. The local head adaptation and 2025 comparison still require your
actual reviewed matchup file. See `EXPERIMENT.md` for fixed choices and caveats.

Included files:

- `resnet_transfer.py`: source training, cohort checks, head adaptation, comparison,
  plots and reproducibility manifest.
- `data/`: 463 validated source candidates, saved group folds and provenance.
- `pretrained/`: actual source checkpoint, source duration-selection checkpoint,
  learning history, held-out GLORIA predictions and source diagnostics.
- `verification/test_transfer.py`: scientific safeguards and synthetic pipeline
  smoke test. Synthetic fixtures are temporary and are not scientific results.

To reproduce source pretraining from a terminal in this folder:

```bash
python resnet_transfer.py --pretrain
```

To check the safeguards:

```bash
python -m unittest discover -s verification -v
```
