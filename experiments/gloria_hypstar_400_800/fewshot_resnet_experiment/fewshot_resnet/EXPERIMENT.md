# GLORIA → HYPSTAR: first few-shot ResNet experiment

Start with **measured chl-a only**, in mg m⁻³ (numerically equal to µg L⁻¹).
The saved RF and the neural network are separate models. RF joblib weights cannot
initialize a ResNet. Both learn from the same GLORIA candidate population; only
the adapted ResNet and the extra RF calibration use the eight local labels.

## Fixed design

| Stage | Data | Use |
|---|---|---|
| Source duration selection | GLORIA: 370 observations, 77 water bodies; validation: 93 observations, 18 other water bodies | Select training epoch from a fixed architecture using log-scale validation MSE |
| Source final pretraining | All 463 GLORIA chl-a candidates from 95 water bodies | Fresh initialization; fit for the selected 103 epochs; exclude Võrtsjärv and duplicate-linked protected groups |
| Local adaptation | Four 2023 + four 2024 V10 events | Update the final linear prediction layer; freeze backbone and GLORIA scaler |
| Development comparison | The same three 2025 events as the RF benchmark: 12 May, 14 July, 11 September | Compare complete predictions and each event's error; no gradients or preprocessing fitted here |
| Final test | 2026 | Not loaded, joined, predicted or scored by this notebook |

The included source checkpoint was actually trained. Its source candidate CSV was
checked against the original GLORIA spectra, metadata and QC: measured chl-a,
official `Flagged == 0`, complete nonnegative 400–800 nm spectra, Turbid/VeryTurbid,
and the original water-body group exclusions. See `data/source_provenance.json`.
The source split reuses fold 1 of the RF's saved group folds. It is an epoch-selection
split, not a new independent test. After selecting the epoch, a fresh model and
scaler are fitted on all 463 source candidates for that fixed duration.

## Spectral inputs and relation to the paper

The linked repository implements a **tabular residual MLP**, not an image ResNet.
Its numerical input count is configurable. Its defaults use seven numerical
columns and 13 optical classes; the published study embeds Spyrakos classes.
This first controlled adaptation uses **81 Rrs samples at 400, 405, …, 800 nm**, the
same spectral inputs as the current RF. These are wavelength samples, not seven
response-weighted satellite bands. Uudeberg Turbid/VeryTurbid is a selection filter
for both models; no categorical embedding is included. This is a new transfer
experiment inspired by the paper, not a numerical reproduction of FSResTL-Chla.

The network has width 32, two residual blocks, LayerNorm, GELU, dropout 0.1 and
9,153 parameters. It uses AdamW with one fixed configuration. We use explicit
water-body groups and a consistent scaler. The upstream script's random splits,
Optuna search and final-fit validation reuse are not used in this experiment.

HYPSTAR CSV reflectance is assumed to be **R = π Rrs**, as supported by the checked
2023 source pair. Divide R by π once. Do not divide already converted Rrs again.
No maximum normalization, new smoothing, binning or extrapolation is added.
Apply the GLORIA band mean and scale to both domains, without refitting on 2025
or local adaptation data. All inputs are within 400–800 nm.

## Few-shot adaptation

The source network predicts `ln(1 + chl-a)`. Report concentrations after
`max(0, exp(prediction) - 1)`. This natural-log transform differs from the original
RF's untransformed target. Both are evaluated in mg m⁻³. No extreme observations
are removed because of their errors.

Only the final linear head is changed: 32 weights plus one bias. The update is
regularized toward the pretrained head. This is head-only fine-tuning, solved
analytically with ridge regression; there is no local backbone training. Its
objective is the mean squared log residual plus `λ × squared head update`, using
source-standardized hidden features. Larger λ keeps predictions closer to the
pretrained model. Choose from **0.01, 0.1, 1.0** using leave-one-event-out prediction
on the eight 2023–2024 adaptation events only; refit the head on all eight with the
chosen λ. This is a limited internal development choice, not independent validation.
There is no selection of a favorable seed, OWT, time window or epoch using 2025.

## Comparators and outputs

| Model | GLORIA training | Local labels used for fitting |
|---|---|---|
| Frozen GLORIA RF | Original saved RF | None |
| 2023–2024 training mean | None | Eight, for a constant mean |
| RF + eight-event log-bias correction | Original saved RF | Eight, for one additive correction to `ln(1 + prediction)` |
| Frozen GLORIA ResNet | Separate neural pretraining | None |
| Few-shot ResNet (head only) | Same pretrained neural network | Eight, for the regularized head update |

The extra RF correction tests whether simple local calibration explains any gain.
It does not replace or alter the frozen RF benchmark. Recompute the saved RF from
the selected spectra and require agreement with the reviewed audit. The 2025
frozen-RF reference is RMSE **8.992**, MAE **6.430**, bias **−5.603**, n = 3.
The eight-event training-mean reference is RMSE **17.715**, n = 3. Stop if these
change: a different cohort or model requires an explicit new comparison.

`selection_2025_model_comparison.csv` reports RMSE, MAE and signed bias on identical
events. `selection_2025_event_errors.csv` contains all three individual errors per
model. Positive bias means overprediction. Three events provide a very uncertain
comparison. Do not treat 2025 as an untouched final test or keep tuning against it.
`all_development_event_predictions.csv` also includes predictions on the eight
adaptation events; those fitted-event errors are not an independent accuracy score.

The spectral overlay retains amplitude in Rrs. The source IQR shading covers the
middle 50% of GLORIA spectra per OWT. The wavelength-by-event heatmap shows
deviation from GLORIA band means in source standard deviations; it describes
spectral distribution shift, not a calibrated probability of validity. The source
learning curve separates fitting from held-out water bodies. Prediction and signed
error plots expose individual 2025 events rather than hiding them in one metric.

## Assumptions retained from the RF experiment

- One observation per independent V10 laboratory event; nearby stations are not
  substituted or pooled as extra independent labels.
- Known, CSV-consistent source links only. Unknown QC and unresolved processing
  alternatives are excluded. Equivalent processing copies count once.
- Default-wind-only flags are allowed provisionally for the four 2024 events.
  Other nonzero flags remain excluded. This does not certify site-specific QC.
- Date-only laboratory events use **12:00 Europe/Tallinn ±60 minutes**, on the same
  local date. This is a proxy for unknown sampling time, not a measured noon time
  or solar noon. Local clock noon is 09:00 UTC in summer and 10:00 UTC in winter.
- One source pair supports the CSV's R scale; a consistent exporter over years is
  assumed. V10 representativeness for the fixed HYPSTAR station is still assumed.
- CDOM slope conversion is irrelevant to this chl-a-only experiment and does not
  enter its target, training or evaluation.

Before interpreting a final 2026 test, settle the source/QC policy, actual sample
times where recoverable, spectral units and spatial matchups, then freeze the
model and processing rules. If the eight-event pool is later enlarged or the
matching rules change, call it a new development experiment and document it.

## Current status

### HYPSTAR comparison: completed

Head adaptation and the 2025 comparison were completed locally using
the reviewed V10 laboratory–HYPSTAR matchups.

| Year | Role | Independent events | Default-wind-only events |
|---|---|---:|---:|
| 2023 | Adaptation | 4 | 0 |
| 2024 | Adaptation | 4 | 4 |
| 2025 | Model comparison and selection | 3 | 0 |

The eight 2023–2024 events were used for local adaptation. The three
2025 events were excluded from fitting and used for development
evaluation. All 2026 observations and labels remain reserved for the
final test.

### Main results

The following chl-a errors were obtained on the same three 2025 events.
RMSE is expressed in mg m⁻³.

| Model | RMSE |
|---|---:|
| Frozen GLORIA Random Forest | 8.99 |
| Frozen GLORIA ResNet | 18.65 |
| ResNet after head-only adaptation | 11.33 |

Head adaptation reduced ResNet RMSE by approximately 39% and improved
all three predictions relative to the frozen ResNet. The frozen RF
remained more accurate on every evaluated event.

These results describe a preliminary comparison based on three events.
They do not establish which method performs best across the wider
Võrtsjärv record. The complete model comparison and individual event
errors are retained in the results files.

### Adaptation and matchup assumptions

- The ResNet backbone and GLORIA spectral scaler remained frozen.
  Only the final prediction head was updated, with regularization
  toward its pretrained weights.
- Regularization was selected using leave-one-event-out prediction
  within the eight adaptation events, without using 2025 labels.
- Date-only laboratory events were matched using 12:00 local clock
  time in Europe/Tallinn, within ±60 minutes on the same local date.
  Noon is a proxy; actual sampling times remain unknown.
- Four 2024 adaptation events used the processor's default-wind
  assumption. Unknown or unresolved source QC was excluded.
- This experiment uses a modified tabular ResNet with head-only
  adaptation. It is not a full reproduction of the published
  FSResTL-Chla method.
- GLORIA pretraining used Turbid and VeryTurbid observations only.
  All-five-OWT pretraining is planned as a separate experiment.

## Notebook execution order

Configure the local data and model paths before running each notebook.

1. `GLORIA_OWT_baseline.ipynb`
   Prepare GLORIA, assign OWTs, exclude Võrtsjärv and train the RF models.

2. `HYPSTAR_apply_saved_GLORIA_RF.ipynb`
   Run the setup and helper cells in order and complete the source/QC
   review in Section 13. Use the reviewed Section 13 audit for this
   experiment; earlier preview metrics are provisional.

3. `fewshot_resnet/HYPSTAR_fewshot_ResNet.ipynb`
   Load the reviewed audit, adapt on the eight 2023–2024 events and
   compare models on the three 2025 events. Keep
   `RETRAIN_SOURCE = False` to use the supplied GLORIA-pretrained
   checkpoint.

Keep the ResNet module, data and pretrained subfolders together.
Do not load or evaluate the reserved 2026 labels during development.

## Sources

- Zhao, S., Liu, Y., Zhang, L., Sun, X. & Tong, Q. (2026). *A few-shot ResNet
  transfer learning method for robust chlorophyll-a retrieval in optically-variable
  waters under distribution shift and data scarcity*. International Journal of
  Applied Earth Observation and Geoinformation, 149, 105294.
  https://doi.org/10.1016/j.jag.2026.105294
- Authors' repository, inspected commit `8f256dffce6bc5a34c29bc85b21d36b304152c5e`:
  https://github.com/zsxdapple/A-few-shot-ResNet-transfer-learning-method-for-Chla-retrieval/blob/8f256dffce6bc5a34c29bc85b21d36b304152c5e/pre-trained.py
- GLORIA candidate selection, official QC, water-body grouping, reference curves
  and original RF outputs: the supplied `GLORIA_complete_workflow.zip`, with
  hashes recorded in `data/source_provenance.json`.
