# Hyperspectral remote sensing for lake water quality prediction
Models that predict **chlorophyll-a (Chl-a)**, **total suspended matter (TSM)** and **coloured dissolved organic matter (CDOM)** in Lake Võrtsjärv, Estonia, from hyperspectral remote-sensing reflectance (Rrs (sr⁻¹)). Transferring retrieval models between optically complex lakes can be challenging, and local calibration may improve performance. Here we learn the relationship from data, combining local HYPSTAR measurements with the global GLORIA dataset.
## Data
| Source | Files | Rows used |
|---|---|---|
| HYPSTAR radiometer on Võrtsjärv, 2023–2025 | `hypstar_spectra_23_25.csv`, `HYPSTAR_to_waterqualityparams_2023_2025.csv` | 450 days (Apr–Oct) |
| GLORIA global dataset ([Lehmann et al., 2023](https://doi.org/10.1038/s41597-023-01973-y)) | `GLORIA_Rrs.csv`, `GLORIA_meta_and_lab.csv`, `GLORIA_qc_flags.csv` | 4,509 (Võrtsjärv excluded) |
| Lab measurements, station V10 | `neeldumised_master.csv` | 15 days (independent test set) |
| Optical water type reference spectra ([Uudeberg et al., 2020](https://doi.org/10.3390/rs12060931)) | `OWT classification/mudel_Ramses_koh.txt` | – |

The HYPSTAR training targets are derived from the spectra by an existing algorithm, not measured in a lab. The lab measurements are used only for the final test. Data files are not included in the repository, at the request of the data owner.

## Notebooks
| Notebook | Purpose |
|---|---|
| `Model_training_neural_networks.ipynb` | **Main notebook**: neural networks, transfer learning, OWT experiments, final training and test-set evaluation |
| `GLORIA cleaning & training.ipynb` | GLORIA exploration, missing wavelengths, comparison of QC-flag filtering variants |
| `hypstar_cleaning.ipynb` | Wavelength range choice, early cleaning |
| `Model_training_HYPSTAR.ipynb` | First HYPSTAR-only RF/XGBoost experiments (superseded) |
| `Model_training_HYPSTAR_and_GLORIA.ipynb` | Shared preprocessing pipeline, grouped CV, baselines, RF, XGBoost, RF tuning |
| `Model_training_XGBoost.ipynb` | XGBoost vs RF, HYPSTAR-only vs pooled training |
| `HYPSTAR_fewshot_ResNet_AllOWT.ipynb` | Gloria pretrained Resnet with 8 local lab samples, 5 validation samples, chl-a prediction ([Zhao et al., 2026](https://doi.org/10.1016/j.jag.2026.105294))
 
Libraries: `pandas`, `numpy`, `scikit-learn`, `xgboost`, `tensorflow`, `matplotlib`, `seaborn`, `joblib`. The notebooks were written for Google Colab; skip the Drive mount cell when running locally.

## Methods
 
**Preprocessing**
- **HYPSTAR:**
  - Drop spectra with negative reflectance.
  - Keep one (the most accurate) spectrum per day (closest to 10:15 UTC).
  - Keep April–October only (ice-free season).
  - Divide reflectance by π to convert it to Rrs.
  - **TSM correction:** the HYPSTAR-derived TSM targets had been computed with an extra π factor (`6.586 + 2728.601 · π · ρw(843)`), which made them ~2.4× higher than the lab values. We removed it with `TSM = 6.586 + (TSM_orig − 6.586) / π`.
  - Distinguish remote-sensing reflectance, Rrs (sr⁻¹) [Rrs(λ) = ρw(λ) / ℼ], from water-leaving reflectance, rho_w (dimensionless) [ρw = ℼ * Rrs(λ)].
    
- **GLORIA:**
  - Remove Võrtsjärv.
  - Drop incomplete spectra and QC-flagged rows.
  - Cut the extreme top 5% of each target.
  - Convert CDOM from 440 nm to 420 nm (assumed slope S = 0.015).
 
**Features:** Rrs at 400–800 nm every 2 nm (201 bands), plus sin/cos day-of-year (hemisphere-corrected).

 **Validation:** grouped 5-fold CV (GLORIA grouped by site, HYPSTAR by month), with RMSE reported per data source. A final independent test on 15 lab-sampled days; HYPSTAR spectra from those dates are excluded from training.
 
**Models:** mean baseline, Random Forest, XGBoost, and an MLP (128-64-32 with layer norm and dropout; a smaller 64-32 variant is used for TSM).

**Training strategies:**
1. HYPSTAR only
2. GLORIA + HYPSTAR pooled
3. **Transfer learning:** pretrain on GLORIA, fine-tune on HYPSTAR with a lower learning rate
4. GLORIA restricted to turbid optical water types (OWT), with plain training and with transfer
5. XGBoost transfer (continue boosting on HYPSTAR)

## Results
 
**Cross-validation on HYPSTAR (RMSE):**
 
| Model | Chl-a (mg/m³) | TSM (mg/L) | CDOM (m⁻¹) |
|---|---|---|---|
| Baseline (mean) | 14.26 | 14.23 | 1.015 |
| NN, HYPSTAR only | 6.77 | 7.74 | 0.692 |
| RF, pooled | 6.75 | 10.11 | 1.038 |
| **NN, transfer** | **4.21** | **7.18** | **0.674** |
 
**Independent lab test set (15 days):**
 
| Target | Best model | Days | RMSE | % of median | R² | Baseline RMSE (training mean) |
|---|---|---|---|---|---|---|
| Chl-a | RF, pooled | 15 | 3.68 | 10% | 0.90 | 11.96 |
| TSM | NN, HYPSTAR only | 14 | 3.23 | 16% | 0.87 | 9.71 |
| CDOM | NN, transfer | 15 | 1.05 | 27% | 0.12 | 1.30 |
 
- Chl-a and TSM are predicted well against lab measurements.
- CDOM is consistently underpredicted, likely because of a mismatch between the HYPSTAR-derived training values and the lab measurements (and the assumed wavelength conversion).
- Transfer learning beats pooling GLORIA with HYPSTAR.
- Restricting GLORIA to turbid OWTs and XGBoost transfer did not help.
 
Final models and test predictions are saved to `final_vortsjarv_models_TSM_pi/`.
 
## Limitations
 
- The HYPSTAR training targets are algorithm-derived, Gloria targets come from measurements.
- An extra π multiplication in the HYPSTAR TSM-target calculation was identified and corrected before rerunning training.
- The test set is small (15 days).
- Neural-network results come from a single seed and may vary between runs.
  
