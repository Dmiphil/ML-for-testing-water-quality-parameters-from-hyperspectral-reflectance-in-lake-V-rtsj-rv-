"""Controlled GLORIA -> HYPSTAR chl-a transfer experiment (400--800 nm).

An independently implemented, small tabular residual network inspired by Zhao et al.
(2026), DOI 10.1016/j.jag.2026.105294. This is an adaptation, not a replication:
81 numerical Rrs features, two residual blocks, no categorical embedding or Optuna.
OWT is the same Turbid/VeryTurbid selection used by the existing RF.
"""
from __future__ import annotations

import copy
import hashlib
import json
import platform
import random
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from torch import nn

WL = np.arange(400, 801, 5)
FEATURES = [f"Rrs_{w}" for w in WL]
FULL_WL = np.arange(400, 801)
POLICY = "known_source_zero_or_default_wind_only"
KNOWN_SOURCE = "source_pair_consistent_with_CSV"
TV = {"Turbid", "VeryTurbid"}
SELECTION_DATES = {"2025-05-12", "2025-07-14", "2025-09-11"}
RIDGE_STRENGTHS = (0.01, 0.1, 1.0)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False,
                                    allow_nan=False), encoding="utf-8")


def versions():
    return {"python": platform.python_version(), "numpy": np.__version__,
            "pandas": pd.__version__, "sklearn": sklearn.__version__,
            "torch": str(torch.__version__)}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


@dataclass(frozen=True)
class PretrainConfig:
    seed: int = 42
    width: int = 32
    blocks: int = 2
    expansion: float = 1.5
    dropout: float = 0.10
    learning_rate: float = 0.001
    weight_decay: float = 0.001
    batch_size: int = 32
    max_epochs: int = 400
    patience: int = 40
    min_delta: float = 0.00001
    heldout_fold: int = 1


class ResidualBlock(nn.Module):
    def __init__(self, width, expansion, dropout):
        super().__init__()
        hidden = int(width * expansion)
        self.net = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, hidden),
                                 nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, width), nn.Dropout(dropout))

    def forward(self, x):
        return x + self.net(x)


class SpectralResNet(nn.Module):
    def __init__(self, cfg: PretrainConfig):
        super().__init__()
        self.input = nn.Linear(len(FEATURES), cfg.width)
        self.blocks = nn.Sequential(*[ResidualBlock(cfg.width, cfg.expansion, cfg.dropout)
                                      for _ in range(cfg.blocks)])
        self.output_norm = nn.LayerNorm(cfg.width)
        self.output_activation = nn.GELU()
        self.head = nn.Linear(cfg.width, 1)

    def encode(self, x):
        return self.output_activation(self.output_norm(self.blocks(self.input(x))))

    def forward(self, x):
        return self.head(self.encode(x)).squeeze(-1)


def validate_source(source):
    required = {"GLORIA_ID", "Chla", "OWT", "water_body_group", "Site_name", *FEATURES}
    missing = required - set(source)
    if missing:
        raise ValueError(f"Missing GLORIA candidate columns: {sorted(missing)}")
    if source.GLORIA_ID.isna().any() or source.GLORIA_ID.duplicated().any():
        raise ValueError("GLORIA_ID must be present and unique.")
    if source.water_body_group.isna().any() or not source.OWT.isin(TV).all():
        raise ValueError("Need known water-body groups and Turbid/VeryTurbid candidates.")
    normalized = (source.Site_name.astype(str) + " " + source.water_body_group.astype(str)).map(
        lambda s: unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower())
    if normalized.str.contains("vortsjarv|virtsjarv|wirzjarv|wirzsee", regex=True).any():
        raise ValueError("Võrtsjärv must be excluded before pretraining.")
    x = source[FEATURES].to_numpy(float)
    y = source.Chla.to_numpy(float)
    if not np.isfinite(x).all() or (x < 0).any():
        raise ValueError("GLORIA inputs must be finite, nonnegative Rrs.")
    if not np.isfinite(y).all() or (y < 0).any():
        raise ValueError("Use finite, nonnegative measured chl-a; no imputed labels.")
    # Prevent even an accidental exact 81-feature copy crossing a validation split.
    hashes = pd.util.hash_pandas_object(source[FEATURES], index=False)
    if source.assign(_hash=hashes).groupby("_hash").water_body_group.nunique().gt(1).any():
        raise ValueError("Exact model-input duplicates span groups; merge their groups first.")
    return x, y


def source_split(source, folds, heldout_fold=1):
    if "target" in folds:
        folds = folds.loc[folds.target.eq("Chla")]
    if folds.GLORIA_ID.duplicated().any() or set(folds.GLORIA_ID) != set(source.GLORIA_ID):
        raise ValueError("Saved GLORIA fold IDs must match the candidate IDs exactly.")
    joined = source[["GLORIA_ID", "water_body_group"]].merge(
        folds[["GLORIA_ID", "water_body_group", "fold"]], on="GLORIA_ID",
        suffixes=("", "_saved"), validate="one_to_one", sort=False)
    if not joined.water_body_group.eq(joined.water_body_group_saved).all():
        raise ValueError("Saved fold groups disagree with candidate groups.")
    if joined.groupby("water_body_group").fold.nunique().gt(1).any():
        raise ValueError("A water body appears in both source fitting and validation.")
    val = joined.fold.eq(heldout_fold).to_numpy()
    if not val.any() or val.all():
        raise ValueError("Need nonempty source fitting and held-out water-body sets.")
    return ~val, val, joined


def _new_model(cfg, y):
    set_seed(cfg.seed)
    model = SpectralResNet(cfg)
    # Initialize output around the source training mean on the log scale.
    with torch.no_grad():
        model.head.bias.fill_(float(np.log1p(y).mean()))
    return model


def _tensor(x):
    return torch.as_tensor(np.asarray(x), dtype=torch.float32)


def _one_epoch(model, x, y_log, optimizer, batch_size):
    model.train()
    order = torch.randperm(len(x))
    for batch in order.split(batch_size):
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.mse_loss(model(x[batch]), y_log[batch])
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite training loss; stop rather than save invalid weights.")
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()


def _optimizer(model, cfg):
    return torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate,
                             weight_decay=cfg.weight_decay)


def inverse_target(log_predictions):
    with np.errstate(over="raise", invalid="raise"):
        values = np.maximum(0.0, np.expm1(np.asarray(log_predictions, dtype=float)))
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite predictions. No events may be silently dropped.")
    return values


def metrics(observed, predicted):
    y, p = np.asarray(observed, float), np.asarray(predicted, float)
    if len(y) != len(p) or len(y) == 0 or not np.isfinite(np.r_[y, p]).all():
        raise ValueError("Metrics require the same nonempty, fully finite event set.")
    return {"n": len(y), "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "MAE": float(mean_absolute_error(y, p)),
            "bias_pred_minus_lab": float(np.mean(p - y)),
            "R2": float(r2_score(y, p)) if len(y) > 1 and np.ptp(y) > 0 else None}


def save_checkpoint(path, model, cfg, scaler, source_hash, extra):
    payload = {"format_version": 1, "architecture": "small_tabular_spectral_resnet",
               "config": asdict(cfg), "features": FEATURES,
               "feature_wavelengths_nm": WL.tolist(), "input_units": "Rrs sr^-1",
               "target": "Chla", "target_units": "mg m^-3",
               "target_transform": "natural_log1p", "owt_scope": sorted(TV),
               "owt_as_input": False, "source_candidates_sha256": source_hash,
               "scaler_mean": scaler.mean_.tolist(), "scaler_scale": scaler.scale_.tolist(),
               "versions": versions(),
               "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
               **extra}
    torch.save(payload, Path(path))


def pretrain(source_file, folds_file, output_dir, cfg=None):
    """Select an epoch on GLORIA groups, then refit all source rows for that epoch count."""
    cfg = cfg or PretrainConfig()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    source = pd.read_csv(source_file)
    x, y = validate_source(source)
    fit, val, fold_table = source_split(source, pd.read_csv(folds_file), cfg.heldout_fold)
    scaler = StandardScaler().fit(x[fit])
    xf, xv = _tensor(scaler.transform(x[fit])), _tensor(scaler.transform(x[val]))
    yf, yv = _tensor(np.log1p(y[fit])), _tensor(np.log1p(y[val]))
    model = _new_model(cfg, y[fit])
    optimizer = _optimizer(model, cfg)
    best_loss, best_epoch, best_state, stale = np.inf, 0, None, 0
    history = []
    for epoch in range(1, cfg.max_epochs + 1):
        _one_epoch(model, xf, yf, optimizer, cfg.batch_size)
        model.eval()
        with torch.no_grad():
            fitting_loss = float(nn.functional.mse_loss(model(xf), yf))
            validation_loss = float(nn.functional.mse_loss(model(xv), yv))
        if not np.isfinite(validation_loss):
            raise RuntimeError("Nonfinite source validation loss.")
        history.append({"epoch": epoch, "source_fit_log_MSE": fitting_loss,
                        "source_validation_log_MSE": validation_loss})
        if validation_loss < best_loss - cfg.min_delta:
            best_loss, best_epoch, stale = validation_loss, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
        if epoch == 1 or epoch % 50 == 0:
            print(f"GLORIA epoch {epoch}: fit log-MSE={fitting_loss:.4f}; "
                  f"held-out-water-body log-MSE={validation_loss:.4f}", flush=True)
        if stale >= cfg.patience:
            break
    if best_state is None:
        raise RuntimeError("No valid pretraining checkpoint.")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        validation_predictions = inverse_target(model(xv).numpy())
    validation = source.loc[val, ["GLORIA_ID", "water_body_group", "OWT", "Chla"]].copy()
    validation["predicted"] = validation_predictions
    validation.to_csv(out / "GLORIA_group_validation_predictions.csv", index=False)
    pd.DataFrame(history).to_csv(out / "GLORIA_epoch_selection_history.csv", index=False)
    fold_table.to_csv(out / "GLORIA_source_split.csv", index=False)
    summary = {"scope": "source_validation_for_epoch_selection_not_an_independent_final_test",
               "n_source_total": len(source), "source_water_body_groups": int(source.water_body_group.nunique()),
               "n_source_fitting": int(fit.sum()), "n_source_validation": int(val.sum()),
               "fitting_groups": int(source.loc[fit, "water_body_group"].nunique()),
               "validation_groups": int(source.loc[val, "water_body_group"].nunique()),
               "selected_epochs": best_epoch,
               "source_validation_metrics_mg_m3": metrics(y[val], validation_predictions)}
    save_checkpoint(out / "GLORIA_group_validation_model.pt", model, cfg, scaler,
                    sha256(source_file), {"stage": "source_group_validation", **summary})
    # Fresh initialization and fresh source-only scaler. No validation rows are
    # reused for early stopping in this refit; the epoch count is already fixed.
    scaler_all = StandardScaler().fit(x)
    xa, ya = _tensor(scaler_all.transform(x)), _tensor(np.log1p(y))
    final = _new_model(cfg, y)
    optimizer = _optimizer(final, cfg)
    for _ in range(best_epoch):
        _one_epoch(final, xa, ya, optimizer, cfg.batch_size)
    final.eval()
    with torch.no_grad():
        h = final.encode(xa).numpy().astype(float)
    save_checkpoint(out / "GLORIA_Chla_ResNet_source.pt", final, cfg, scaler_all,
                    sha256(source_file),
                    {"stage": "source_refit_all_candidates", **summary,
                     "hidden_mean": h.mean(axis=0).tolist(),
                     "hidden_scale": np.where(h.std(axis=0) > 1e-8, h.std(axis=0), 1.0).tolist(),
                     "source_exclusion": "same protected Võrtsjärv groups and QC as RF candidate file",
                     "target_events_used_for_pretraining": 0})
    write_json(out / "GLORIA_pretraining_summary.json", {**summary, "config": asdict(cfg),
               "source_candidates_sha256": sha256(source_file), "versions": versions()})
    print(f"Selected {best_epoch} epochs; refitted on {len(source)} GLORIA rows. "
          "No HYPSTAR labels used.", flush=True)
    return summary


def load_pretrained(path, source_file=None):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("features") != FEATURES or checkpoint.get("input_units") != "Rrs sr^-1":
        raise ValueError("Checkpoint spectral inputs do not match this experiment.")
    if checkpoint.get("target_transform") != "natural_log1p" or checkpoint.get("stage") != "source_refit_all_candidates":
        raise ValueError("Use the final source-pretrained chl-a checkpoint.")
    if source_file is not None and checkpoint["source_candidates_sha256"] != sha256(source_file):
        raise ValueError("GLORIA candidate file differs from the pretrained source. Retrain explicitly first.")
    model = SpectralResNet(PretrainConfig(**checkpoint["config"]))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, checkpoint


def _bool_column(series, name):
    table = {True: True, False: False, 1: True, 0: False,
             "true": True, "false": False, "1": True, "0": False}
    values = series.map(lambda v: table.get(v.lower() if isinstance(v, str) else v, None))
    if values.isna().any():
        raise ValueError(f"Missing or unrecognized {name} values.")
    return values.astype(bool)


def load_events(path):
    """Read reviewed policy audit, or the user's saved included chl-a subset."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Use the V10_QC_policy_evaluation_audit.csv "
                                "saved by the completed source-QC review in your RF notebook.")
    # Inspect only year metadata first. Never load a target column from a 2026 file.
    years = pd.read_csv(path, usecols=["Year"])["Year"]
    if years.isna().any() or not years.isin([2023, 2024, 2025]).all():
        raise ValueError("This development input must contain only 2023–2025. Do not supply 2026 labels.")
    a = pd.read_csv(path, low_memory=False)
    required = {"qc_policy", "target", "included", "SPECTRA_ID", "Year", "station_id", "Station",
                "observed", "predicted", "OWT", "source_link_status", "default_wind_only",
                "match_status", "sampling_date", "target_datetime_UTC", "hypstar_datetime_UTC",
                "match_time_rule", "time_offset_minutes", "window_minutes"}
    if not required.issubset(a):
        raise ValueError(f"Use the reviewed policy audit, not the earlier preview table. Missing: {sorted(required-set(a))}")
    a["included"] = _bool_column(a.included, "included")
    events = a.loc[a.qc_policy.eq(POLICY) & a.target.eq("Chla") & a.included].copy()
    events["default_wind_only"] = _bool_column(events.default_wind_only, "default_wind_only")
    if "unknown_sources_included" in events and _bool_column(events.unknown_sources_included, "unknown_sources_included").any():
        raise ValueError("Unknown QC sources cannot enter this experiment.")
    if not events.source_link_status.eq(KNOWN_SOURCE).all():
        raise ValueError("Unknown or unresolved source links remain in the selected events.")
    if not events.Station.astype(str).str.strip().str.upper().eq("V10").all():
        raise ValueError("Use only the agreed V10 sampling station.")
    if not events.OWT.isin(TV).all() or not events.match_status.eq("matched_TV").all():
        raise ValueError("All included events must be valid Turbid/VeryTurbid matchups.")
    if not np.isfinite(events[["observed", "predicted"]].to_numpy(float)).all() or (events.observed < 0).any():
        raise ValueError("Included chl-a labels and frozen-RF predictions must be finite.")
    keys = ["Expedition", "station_id"] if "Expedition" in events else ["station_id"]
    if events.duplicated(keys).any() or events.SPECTRA_ID.duplicated().any() or events.SPECTRA_ID.isna().any():
        raise ValueError("Need one unique spectrum per independent laboratory event.")
    counts = events.groupby("Year").size().to_dict()
    if counts != {2023: 4, 2024: 4, 2025: 3}:
        raise ValueError(f"Expected 4 + 4 adaptation events and 3 selection events; found {counts}. "
                         "Resolve the event/QC difference before comparing models.")
    events["sampling_date"] = pd.to_datetime(events.sampling_date, errors="raise").dt.strftime("%Y-%m-%d")
    if set(events.loc[events.Year.eq(2025), "sampling_date"]) != SELECTION_DATES:
        raise ValueError("The 2025 event set differs from the previously reported three-event benchmark.")
    if not events.window_minutes.eq(60).all():
        raise ValueError("Expected the frozen ±60-minute time window.")
    offsets = pd.to_numeric(events.time_offset_minutes, errors="raise")
    if not np.isfinite(offsets).all() or offsets.abs().gt(60).any():
        raise ValueError("A selected spectrum lies outside the declared time window.")
    target_time = pd.to_datetime(events.target_datetime_UTC, utc=True, errors="raise")
    spectrum_time = pd.to_datetime(events.hypstar_datetime_UTC, utc=True, errors="raise")
    actual_offsets = (spectrum_time - target_time).dt.total_seconds() / 60
    if not np.allclose(offsets, actual_offsets, atol=1e-6, rtol=0):
        raise ValueError("Audited time offsets disagree with the recorded timestamps.")
    noon_proxy = events.match_time_rule.eq("date_only_local_clock_noon_proxy")
    local_target = target_time.dt.tz_convert("Europe/Tallinn")
    if not (local_target.loc[noon_proxy].dt.hour.eq(12)
            & local_target.loc[noon_proxy].dt.minute.eq(0)).all():
        raise ValueError("Date-only events must retain the local clock-noon proxy.")
    if not spectrum_time.dt.tz_convert("Europe/Tallinn").dt.strftime("%Y-%m-%d").eq(events.sampling_date).all():
        raise ValueError("A selected spectrum falls outside the laboratory event's local date.")
    wind_counts = events.groupby("Year").default_wind_only.sum().astype(int).to_dict()
    if wind_counts != {2023: 0, 2024: 4, 2025: 0}:
        raise ValueError(f"Default-wind event counts differ from the frozen cohort: {wind_counts}.")
    if "qc_screen_status" in events:
        valid = events.qc_screen_status.eq("accepted_by_strict_screen") | events.default_wind_only
        if not valid.all():
            raise ValueError("A non-wind exclusion or unknown QC remains in this cohort.")
    events["event_key"] = events[keys].astype(str).agg("|".join, axis=1)
    events["split"] = np.where(events.Year.eq(2025), "selection_2025", "adaptation_2023_2024")
    events = events.sort_values(["Year", "sampling_date", "event_key"]).reset_index(drop=True)
    reference = metrics(events.loc[events.Year.eq(2025), "observed"],
                        events.loc[events.Year.eq(2025), "predicted"])
    for key, expected in {"RMSE": 8.992, "MAE": 6.430, "bias_pred_minus_lab": -5.603}.items():
        if abs(reference[key] - expected) > 0.005:
            raise ValueError(f"RF {key}={reference[key]:.4f} differs from the frozen benchmark {expected}. "
                             "Check cohort, targets and saved predictions before proceeding.")
    return events


def load_rf(path, n_source):
    bundle = joblib.load(path)
    required = {"estimator", "feature_columns", "input_units", "target", "target_transform",
                "trained_owt", "excluded_water_body_groups", "sklearn_version", "n_training"}
    if not isinstance(bundle, dict) or not required.issubset(bundle):
        raise ValueError("Use the full saved GLORIA RF Chla bundle.")
    if bundle["sklearn_version"] != sklearn.__version__:
        raise RuntimeError(f"RF saved with sklearn {bundle['sklearn_version']}; running {sklearn.__version__}. "
                           "Use the same Python environment as your successful RF evaluation.")
    if bundle["feature_columns"] != FEATURES or bundle["target"] != "Chla" or bundle["target_transform"] != "none":
        raise ValueError("RF input/target schema differs from the agreed experiment.")
    if bundle["input_units"] != "Rrs sr^-1":
        raise ValueError("Expected the RF to consume Rrs in sr^-1.")
    if set(bundle["trained_owt"]) != TV or bundle["n_training"] != n_source:
        raise ValueError("RF source scope or training count differs from the supplied source candidates.")
    if not any("vortsjarv" in g.lower() for g in bundle["excluded_water_body_groups"]):
        raise ValueError("Cannot verify the RF's Võrtsjärv exclusion.")
    return bundle


def selected_hypstar_inputs(path, events, reflectance_kind="R"):
    if reflectance_kind not in {"R", "Rrs"}:
        raise ValueError("Set reflectance_kind only from the established export provenance.")
    ids = set(events.SPECTRA_ID)
    required = ["SPECTRA_ID", "DateTime", *map(str, FULL_WL)]
    pieces = []
    for chunk in pd.read_csv(path, usecols=required, chunksize=2000, encoding="utf-8-sig"):
        selected = chunk.loc[chunk.SPECTRA_ID.isin(ids)]
        if len(selected):
            pieces.append(selected)
    if not pieces:
        raise ValueError("No selected spectrum IDs were found in the HYPSTAR CSV.")
    selected = pd.concat(pieces, ignore_index=True)
    if selected.SPECTRA_ID.duplicated().any() or set(selected.SPECTRA_ID) != ids:
        raise ValueError("Missing or duplicate selected spectrum IDs in HYPSTAR.")
    selected = selected.set_index("SPECTRA_ID").loc[events.SPECTRA_ID].reset_index()
    dates = pd.to_datetime(selected.DateTime, format="%m/%d/%Y %H:%M", errors="raise", utc=True)
    if not np.array_equal(dates.dt.year.to_numpy(), events.Year.to_numpy()):
        raise ValueError("HYPSTAR spectrum year disagrees with its event.")
    recorded = pd.to_datetime(events.hypstar_datetime_UTC, utc=True, errors="raise")
    if ((dates - recorded).abs() > pd.Timedelta(seconds=60)).any():
        raise ValueError("CSV time differs from the audited matched spectrum time.")
    all_bands = selected[list(map(str, FULL_WL))].to_numpy(float)
    if not np.isfinite(all_bands).all() or (all_bands < 0).any() or (np.ptp(all_bands, axis=1) <= 0).any():
        raise ValueError("Selected HYPSTAR spectra fail the original 401-band numerical screen.")
    # Divide by pi once only for R. No max normalization, binning or smoothing.
    return all_bands[:, np.searchsorted(FULL_WL, WL)] / (np.pi if reflectance_kind == "R" else 1.0)


def representations(model, checkpoint, rrs):
    scaled = (np.asarray(rrs, float) - np.array(checkpoint["scaler_mean"])) / np.array(checkpoint["scaler_scale"])
    model.eval()
    with torch.no_grad():
        x = _tensor(scaled)
        h = model.encode(x).numpy().astype(float)
        logp = model(x).numpy().astype(float)
    return h, logp


def adaptation_features(h, checkpoint):
    z = (np.asarray(h) - np.array(checkpoint["hidden_mean"])) / np.array(checkpoint["hidden_scale"])
    return np.column_stack([z, np.ones(len(z))])


def fit_head_delta(features, frozen_log, measured, strength):
    """Ridge update anchored to the pretrained head, solved in the small dual space.

    mean((log1p(y) - frozen_log - F @ delta)**2) + strength * ||delta||**2
    Both weight changes and bias change are penalized. No backbone parameters move.
    """
    a = np.asarray(features, float)
    residual = np.log1p(np.asarray(measured, float)) - np.asarray(frozen_log, float)
    if strength <= 0 or len(a) != len(residual) or len(a) == 0:
        raise ValueError("Invalid adaptation inputs or nonpositive regularization.")
    return a.T @ np.linalg.solve(a @ a.T + len(a) * strength * np.eye(len(a)), residual)


def choose_head_strength(features, frozen_log, y, event_keys, strengths=RIDGE_STRENGTHS):
    """Only the eight adaptation labels enter this leave-one-event-out choice."""
    if len(y) != 8 or len(set(event_keys)) != 8:
        raise ValueError("Adaptation requires eight independent laboratory events.")
    rows = []
    for strength in strengths:
        for heldout in range(len(y)):
            fit = np.arange(len(y)) != heldout
            delta = fit_head_delta(features[fit], frozen_log[fit], np.asarray(y)[fit], strength)
            pred = inverse_target([frozen_log[heldout] + features[heldout] @ delta])[0]
            rows.append({"strength": strength, "event_key": event_keys[heldout],
                         "observed": float(y[heldout]), "predicted": float(pred)})
    predictions = pd.DataFrame(rows)
    summaries = pd.DataFrame([{"strength": strength, **metrics(g.observed, g.predicted)}
                              for strength, g in predictions.groupby("strength", sort=True)])
    chosen = float(summaries.sort_values(["RMSE", "strength"], ascending=[True, False]).iloc[0].strength)
    return chosen, predictions, summaries


def update_model_head(model, checkpoint, delta):
    adapted = copy.deepcopy(model)
    scale, mean = np.array(checkpoint["hidden_scale"]), np.array(checkpoint["hidden_mean"])
    with torch.no_grad():
        adapted.head.weight.add_(_tensor(delta[:-1] / scale).reshape(1, -1))
        adapted.head.bias.add_(_tensor([delta[-1] - np.sum(delta[:-1] * mean / scale)]))
    adapted.eval()
    return adapted


def run_transfer(source_file, checkpoint_file, audit_file, hypstar_file, rf_file,
                 output_dir, reflectance_kind="R"):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    source = pd.read_csv(source_file)
    validate_source(source)
    events = load_events(audit_file)
    rrs = selected_hypstar_inputs(hypstar_file, events, reflectance_kind)
    rf = load_rf(rf_file, len(source))
    rf_predictions = rf["estimator"].predict(rrs)
    if not np.allclose(rf_predictions, events.predicted, rtol=1e-7, atol=1e-6):
        raise ValueError("The RF predictions do not reproduce the reviewed audit. "
                         "Check model file, spectrum IDs and the R/pi conversion.")
    model, checkpoint = load_pretrained(checkpoint_file, source_file)
    h, frozen_log = representations(model, checkpoint, rrs)
    features = adaptation_features(h, checkpoint)
    adaptation = events.Year.isin([2023, 2024]).to_numpy()
    selection = events.Year.eq(2025).to_numpy()
    # Only adaptation labels enter fitting and hyperparameter choice. Selection
    # labels are used for the cohort checks and evaluation, never for fitting.
    # The source scaler and backbone remain frozen.
    y_train = events.loc[adaptation, "observed"].to_numpy(float)
    chosen, loo, loo_summary = choose_head_strength(
        features[adaptation], frozen_log[adaptation], y_train,
        events.loc[adaptation, "event_key"].tolist())
    delta = fit_head_delta(features[adaptation], frozen_log[adaptation], y_train, chosen)
    adapted = update_model_head(model, checkpoint, delta)
    _, adapted_log = representations(adapted, checkpoint, rrs)
    np.testing.assert_allclose(adapted_log, frozen_log + features @ delta, rtol=2e-5, atol=2e-5)
    changed = [key for key, value in adapted.state_dict().items()
               if not torch.equal(value, model.state_dict()[key])]
    if set(changed) - {"head.weight", "head.bias"}:
        raise AssertionError("Adaptation unexpectedly modified the backbone.")
    local_mean = float(y_train.mean())
    rf_log_shift = float(np.mean(np.log1p(y_train) - np.log1p(rf_predictions[adaptation])))
    results = {"Frozen GLORIA RF": rf_predictions,
               "2023–2024 training mean": np.full(len(events), local_mean),
               "RF + eight-event log-bias correction": inverse_target(np.log1p(rf_predictions) + rf_log_shift),
               "Frozen GLORIA ResNet": inverse_target(frozen_log),
               "Few-shot ResNet (head only)": inverse_target(adapted_log)}
    long = []
    for name, predicted in results.items():
        row = events.copy()
        row["model"] = name
        row["model_prediction_mg_m3"] = predicted
        row["error_pred_minus_lab_mg_m3"] = predicted - row.observed
        row["absolute_error_mg_m3"] = np.abs(predicted - row.observed)
        long.append(row)
    long = pd.concat(long, ignore_index=True)
    validation = long.loc[long.Year.eq(2025)].copy()
    summary = pd.DataFrame([{"model": name, **metrics(g.observed, g.model_prediction_mg_m3),
                              "units": "mg m^-3", "period": "selection_2025"}
                            for name, g in validation.groupby("model", sort=False)])
    mean_row = summary.loc[summary.model.eq("2023–2024 training mean")].iloc[0]
    if abs(mean_row.RMSE - 17.715) > 0.005:
        raise ValueError("The eight-event training-mean benchmark changed. Review the cohort before proceeding.")
    events.to_csv(out / "Chla_frozen_event_cohort.csv", index=False)
    loo.to_csv(out / "adaptation_only_leave_one_event_out.csv", index=False)
    loo_summary.to_csv(out / "adaptation_only_strength_selection.csv", index=False)
    long.to_csv(out / "all_development_event_predictions.csv", index=False)
    validation.to_csv(out / "selection_2025_event_errors.csv", index=False)
    summary.to_csv(out / "selection_2025_model_comparison.csv", index=False)
    torch.save({**checkpoint, "stage": "hypstar_head_adaptation_2023_2024",
                "state_dict": {k: v.detach().cpu().clone() for k, v in adapted.state_dict().items()},
                "adaptation_event_keys": events.loc[adaptation, "event_key"].tolist(),
                "adaptation_years": [2023, 2024], "ridge_strength": chosen,
                "ridge_strength_selection": "leave_one_event_out_on_eight_adaptation_events_only",
                "adaptation_delta": delta.tolist(), "selection_labels_used_in_fit": False,
                "final_test_year": 2026, "final_test_labels_read": False},
               out / "HYPSTAR_Chla_ResNet_head_adapted.pt")
    manifest = {"experiment": "GLORIA_to_HYPSTAR_chla_81_band_residual_MLP_head_transfer",
                "fitted_target": "measured chl-a", "units": "mg m^-3", "versions": versions(),
                "source_candidates_sha256": sha256(source_file), "source_checkpoint_sha256": sha256(checkpoint_file),
                "reviewed_audit_sha256": sha256(audit_file), "rf_model_sha256": sha256(rf_file),
                "hypstar_csv_sha256": sha256(hypstar_file),
                "event_manifest_sha256": sha256(out / "Chla_frozen_event_cohort.csv"),
                "adaptation_event_keys": events.loc[adaptation, "event_key"].tolist(),
                "selection_event_keys": events.loc[selection, "event_key"].tolist(),
                "selection_dates": sorted(SELECTION_DATES), "n_adaptation": int(adaptation.sum()),
                "n_selection": int(selection.sum()), "source_Rrs_features": FEATURES,
                "hypstar_reflectance_kind": reflectance_kind,
                "Rrs_calculation": "CSV / pi" if reflectance_kind == "R" else "CSV unchanged",
                "normalization": "band-wise source-only standardization, unchanged during adaptation",
                "local_adaptation": "ridge-regularized final linear head update anchored to source weights",
                "extra_RF_calibration_baseline": "one mean log1p residual fitted on the eight adaptation events",
                "RF_log1p_bias_correction": rf_log_shift,
                "trainable_head_coefficients": len(delta), "ridge_candidates": list(RIDGE_STRENGTHS),
                "selected_ridge_strength": chosen, "selection_2025_used_for_hyperparameter_tuning": False,
                "final_test_year": 2026, "final_test_labels_read": False,
                "qc_policy": POLICY, "unknown_QC_included": False,
                "default_wind_event_counts": events.groupby("Year").default_wind_only.sum().astype(int).to_dict(),
                "timing_rule_counts": events.match_time_rule.value_counts().to_dict(),
                "assumptions": ["Same V10 spatial representativeness as the RF experiment.",
                                "Date-only laboratory times use local clock noon ±60 minutes as a proxy.",
                                "Default-wind-only processor flags are allowed provisionally; other nonzero flags excluded.",
                                "R scale supported by one paired 2023 source; consistent export assumed across years.",
                                "2025 has three selection events and is not the final independent test.",
                                "No guarantee this architecture or adaptation improves on RF."]}
    write_json(out / "experiment_manifest.json", manifest)
    return events, rrs, long, summary, loo_summary, checkpoint


def make_plots(events, rrs, predictions, loo_summary, checkpoint, source_file, output_dir):
    import matplotlib.pyplot as plt
    out = Path(output_dir)
    source = pd.read_csv(source_file)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), constrained_layout=True)
    colors = {"Turbid": "#ad9820", "VeryTurbid": "#df741b"}
    for owt in ["Turbid", "VeryTurbid"]:
        arr = source.loc[source.OWT.eq(owt), FEATURES].to_numpy(float)
        lo, med, hi = np.percentile(arr, [25, 50, 75], axis=0)
        axes[0].fill_between(WL, lo, hi, color=colors[owt], alpha=0.16)
        axes[0].plot(WL, med, color=colors[owt], label=f"GLORIA {owt}: median + IQR")
    for split, style, color in [("adaptation_2023_2024", "-", "#335b80"),
                                ("selection_2025", "--", "#ab3964")]:
        selected = events.split.eq(split).to_numpy()
        for k, spectrum in enumerate(rrs[selected]):
            axes[0].plot(WL, spectrum, style, color=color, alpha=0.65, lw=0.8,
                         label=split.replace("_", " ") if k == 0 else None)
    axes[0].set(xlabel="Wavelength (nm)", ylabel="Rrs (sr⁻¹)", title="Source spectra and the 11 local inputs")
    axes[0].legend(fontsize=7)
    # Scaled deviations show covariate shift, not a calibrated applicability probability.
    z = (rrs - np.array(checkpoint["scaler_mean"])) / np.array(checkpoint["scaler_scale"])
    im = axes[1].imshow(z, aspect="auto", cmap="RdBu_r", vmin=-4, vmax=4,
                         extent=[397.5, 802.5, len(events)-0.5, -0.5])
    axes[1].set_yticks(range(len(events)), events.sampling_date)
    axes[1].axhline(7.5, color="black", lw=1.2)
    axes[1].set(xlabel="Wavelength (nm)", title="Deviation from GLORIA band mean (SD)")
    fig.colorbar(im, ax=axes[1], label="Source standard deviations; display limited to ±4")
    fig.savefig(out / "source_to_HYPSTAR_spectra.png", dpi=170)
    plt.close(fig)
    selected = predictions.loc[predictions.Year.eq(2025)]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4), constrained_layout=True)
    models = selected.model.unique()
    model_colors = ["#2e6d9d", "#969696", "#218c83", "#b39520", "#c94152"]
    for name, color in zip(models, model_colors):
        group = selected.loc[selected.model.eq(name)]
        axes[0].scatter(group.observed, group.model_prediction_mg_m3, s=48, facecolors="none",
                        edgecolors=color, label=name)
        axes[1].plot(group.sampling_date, group.error_pred_minus_lab_mg_m3,
                     "o-", color=color, label=name)
    upper = float(max(selected.observed.max(), selected.model_prediction_mg_m3.max()) * 1.1)
    axes[0].plot([0, upper], [0, upper], "k--", lw=1)
    axes[0].set(xlabel="Measured chl-a (mg m⁻³)", ylabel="Predicted chl-a (mg m⁻³)",
                title="Identical three 2025 selection events", xlim=(0, upper), ylim=(0, upper))
    axes[0].legend(fontsize=7)
    axes[1].axhline(0, color="black", linestyle="--", lw=1)
    axes[1].set(xlabel="V10 laboratory date", ylabel="Prediction − measurement (mg m⁻³)",
                title="Each event's error; 2026 unused")
    axes[1].tick_params(axis="x", labelrotation=25)
    fig.savefig(out / "selection_2025_predictions_and_event_errors.png", dpi=170)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(5.5, 3.3), constrained_layout=True)
    ax.semilogx(loo_summary.strength, loo_summary.RMSE, "o-", color="#335b80")
    ax.set(xlabel="Head update regularization (larger = smaller update)",
           ylabel="Leave-one-event-out RMSE (mg m⁻³)",
           title="Adaptation choice uses only eight 2023–2024 events")
    fig.savefig(out / "adaptation_only_regularization_choice.png", dpi=170)
    plt.close(fig)


def make_pretraining_plot(output_dir):
    import matplotlib.pyplot as plt
    out = Path(output_dir)
    history = pd.read_csv(out / "GLORIA_epoch_selection_history.csv")
    summary = json.loads((out / "GLORIA_pretraining_summary.json").read_text())
    validation = pd.read_csv(out / "GLORIA_group_validation_predictions.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), constrained_layout=True)
    axes[0].plot(history.epoch, history.source_fit_log_MSE, label="GLORIA fitting groups", color="#335b80")
    axes[0].plot(history.epoch, history.source_validation_log_MSE, label="GLORIA validation groups", color="#c94152")
    axes[0].axvline(summary["selected_epochs"], color="gray", ls="--", label=f"Selected: {summary['selected_epochs']} epochs")
    axes[0].set(xlabel="Epoch", ylabel="MSE of ln(1 + chl-a)", title="Choose duration on GLORIA only")
    axes[0].legend(fontsize=7)
    rf_path = out / "GLORIA_same_fold_RF_ResNet_comparison.csv"
    rf = pd.read_csv(rf_path).set_index("GLORIA_ID") if rf_path.is_file() else None
    if rf is not None and (set(rf.index) != set(validation.GLORIA_ID)
                           or not np.allclose(rf.loc[validation.GLORIA_ID, "Chla"], validation.Chla)):
        rf = None
    upper = float(max(validation.Chla.max(), validation.predicted.max()) * 1.1)
    for axis, log_axes in [(axes[1], False), (axes[2], True)]:
        axis.scatter(validation.Chla, validation.predicted, s=13, alpha=.55, color="#c94152", label="Residual network")
        if rf is not None:
            axis.scatter(validation.Chla, rf.loc[validation.GLORIA_ID, "predicted_RF"],
                         s=13, alpha=.55, color="#335b80", label="RF, same held-out fold")
        lower = .03 if log_axes else 0
        axis.plot([lower, upper], [lower, upper], "k--", lw=.8)
        if log_axes:
            axis.set_xscale("log")
            axis.set_yscale("log")
        axis.set(xlabel="Measured chl-a (mg m⁻³)", ylabel="Predicted chl-a (mg m⁻³)",
                 title=f"{len(validation)} GLORIA validation rows" + ("; log axes" if log_axes else ""),
                 xlim=(lower, upper), ylim=(lower, upper))
        axis.legend(fontsize=7)
    fig.suptitle("Source pretraining diagnostic — no HYPSTAR labels used", fontsize=12)
    path = out / "GLORIA_pretraining_diagnostics.png"
    fig.savefig(path, dpi=165)
    plt.close(fig)
    return path


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pretrain", action="store_true", help="Pretrain source model only; no HYPSTAR input needed.")
    parser.add_argument("--source", type=Path, default=Path(__file__).parent / "data/candidates_Chla.csv")
    parser.add_argument("--folds", type=Path, default=Path(__file__).parent / "data/fold_assignments_Chla.csv")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "pretrained")
    args = parser.parse_args()
    if args.pretrain:
        pretrain(args.source, args.folds, args.output)
        make_pretraining_plot(args.output)
    else:
        parser.error("Use the step-by-step notebook for the transfer comparison, or pass --pretrain.")
