## HYPSTAR–ResNet comparison

A ResNet pretrained on GLORIA, excluding Võrtsjärv, was adapted using **eight V10 laboratory–HYPSTAR matchups from 2023–2024**. Only the final prediction head was updated.

Evaluation on the same **three 2025 events** gave chl-a RMSEs of **18.65 mg m⁻³** for the frozen ResNet, **11.33 mg m⁻³** after adaptation, and **8.99 mg m⁻³** for the frozen GLORIA Random Forest.

Adaptation improved the ResNet; the RF remained most accurate. Results are preliminary because of the small evaluation set and retained noon-matching and default-wind assumptions. **2026 remains untouched and reserved for the final test.**

# GLORIA workflow — 400–800 nm only

Open `GLORIA_OWT_baseline.ipynb`

## Start

1. Unzip the package, open the notebook from this folder, and keep its `data/` folder alongside it.
2. Read the explanation before each code cell. The saved outputs let you inspect results immediately.
3. To reproduce, install `requirements.txt` in your chosen environment and run all cells.
4. For a script run, open a terminal in this package folder and run `python gloria_workflow.py`.
   The script refreshes results and figures, but does not refresh the notebook's saved outputs.

## What changed

All spectral processing uses 400–800 nm, inclusive: OWT classification, reference cropping,
numeric spectral checks, exact-duplicate detection, diagnostic plots and RF inputs.
OWT uses all 401 bands at 1 nm spacing. RF retains the 81 raw Rrs inputs at 5 nm spacing,
all within the same limits. These are hyperspectral samples, not satellite response-weighted bands.
Original raw files are unchanged; additional reflectance columns are discarded after reading.
Official quality flags are retained as supplied, including the aggregate flag.

## Steps

1. Check CSV record widths and IDs; join reflectance, lab metadata and QC by GLORIA_ID.
2. Inspect wavelength availability, locations and laboratory-target availability.
3. Compare each complete 400–800 nm spectrum with the five cropped fixed OWT references.
4. Keep Turbid/VeryTurbid rows meeting QC, nonnegative Rrs and measured-target requirements;
   exclude all protected Võrtsjärv groups.
5. Train fixed Random Forest baselines independently for Chla, TSS and aCDOM440.
6. Validate with five-fold GroupKFold and compare with DummyMean and the all-OWT training comparator.

## Results

6,208 of 7,572 spectra are complete and scoreable within 400–800 nm; 1,364 remain Unknown.
The counts by OWT are Clear 3,378; Moderate 1,338; Turbid 646; VeryTurbid 609; Brown 237.

RF_TV results below are pooled grouped out-of-fold estimates on held-out water bodies:

| Target | Rows | Groups | RMSE | MAE | R² | Units |
| --- | --- | --- | --- | --- | --- | --- |
| Chla | 463 | 95 | 184.35 | 46.63 | -0.004 | mg m⁻³ |
| TSS | 704 | 145 | 46.87 | 24.46 | 0.167 | mg L⁻¹ |
| aCDOM440 | 596 | 131 | 2.38 | 1.55 | -0.177 | m⁻¹ |

These are starting GLORIA baselines, not validated HYPSTAR performance. The chlorophyll RF has
R² near zero and CDOM performs worse than DummyMean. More usable spectra do not guarantee strong
predictions. Inspect the measured/predicted plots, target ranges and largest-error observations.
No hyperparameters were tuned and no high-error record was discarded after validation.

## Scientific interpretation

- This is an explicitly documented 400–800 nm adaptation of the Uudeberg implementation.
  The same reference curves are cropped; they are not rebuilt from GLORIA.
- OWT labels indicate similarity to the five fixed reference types, not measured concentration
  thresholds. Similarity scores and margins are not probabilities.
- Missing or constant spectra remain Unknown; unavailable wavelengths are not extrapolated.
- GLORIA TSS in g m⁻³ equals mg L⁻¹. aCDOM440 is distinct from aCDOM420.
- Each target uses its own measured labels. Chlorophyll plus pheophytin is kept separate from Chla.
- Võrtsjärv remains outside fitting and CV. The group map merges known aliases, cross-border names and exact duplicate spectra; review the map for additional confirmed aliases.
- A zero combined flag means no recorded QC failure; some individual tests may be unassessed.
- The original reference sampling provenance and overlap with GLORIA/Võrtsjärv are not independently authenticated. Coastal connectivity, nearby sites and shared methods may still cause dependencies.
- Future HYPSTAR use must retain the same range, Rrs units, OWT references and feature order,
  and must be evaluated against independent lab measurements on untouched dates/years.

## Contents

- Executed notebook, matching `gloria_workflow.py`, and `requirements.txt`.
- `data/`: unchanged GLORIA CSVs and reference files.
- `results_400_800/`: spectral coverage, OWT assignments, per-site summaries, selection counts,
  training candidates, target ranges, group map, fold assignments, OOF predictions and metrics.
- `results_400_800/figures/`: spectra, OWT matches, site distributions, selection plots,
  measured/predicted values, residuals, model comparison and the workflow overview.
- `results_400_800/models/`: three final RF_TV models fitted after evaluation on all eligible
  source rows. Loading joblib files requires trust in their origin and compatible software.
- `run_manifest.json`: input hashes, units, wavelengths, RF settings and software versions.
- `verification.json`: execution, range, group separation, model and regression checks.

## References

- GLORIA: https://doi.org/10.1038/s41597-023-01973-y
- Uudeberg OWT similarity method: https://doi.org/10.3390/rs11192297
- Supplied `mudel_Ramses_koh.txt` and `Uudeberg_OWT_R_to_Python.ipynb` conventions, adapted here to 400–800 nm.
