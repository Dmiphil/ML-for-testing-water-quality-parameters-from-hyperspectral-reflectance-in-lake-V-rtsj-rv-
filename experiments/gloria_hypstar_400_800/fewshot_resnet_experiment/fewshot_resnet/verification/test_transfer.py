"""Safeguards and temporary synthetic smoke tests; these are not local accuracy results."""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import resnet_transfer as rt


class ScientificSafeguards(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = pd.read_csv(ROOT / "data/candidates_Chla.csv")
        cls.model, cls.checkpoint = rt.load_pretrained(
            ROOT / "pretrained/GLORIA_Chla_ResNet_source.pt", ROOT / "data/candidates_Chla.csv")

    def test_source_has_same_range_and_excludes_protected_lake(self):
        x, y = rt.validate_source(self.source)
        self.assertEqual(x.shape, (463, 81))
        self.assertEqual(list(rt.WL[[0, -1]]), [400, 800])
        self.assertEqual(len(y), 463)
        bad = self.source.copy()
        bad.loc[0, "Site_name"] = "Lake Võrtsjärv"
        with self.assertRaisesRegex(ValueError, "Võrtsjärv"):
            rt.validate_source(bad)

    def test_source_validation_groups_are_disjoint(self):
        folds = pd.read_csv(ROOT / "data/fold_assignments_Chla.csv")
        fit, val, _ = rt.source_split(self.source, folds)
        self.assertEqual((fit.sum(), val.sum()), (370, 93))
        self.assertFalse(set(self.source.loc[fit, "water_body_group"]) &
                         set(self.source.loc[val, "water_body_group"]))
        bad = folds.copy()
        group = bad.water_body_group.value_counts().index[0]
        ids = bad.index[bad.water_body_group.eq(group)]
        bad.loc[ids[0], "fold"] = (int(bad.loc[ids[1], "fold"]) % 5) + 1
        with self.assertRaisesRegex(ValueError, "both source"):
            rt.source_split(self.source, bad)

    def test_head_update_changes_only_head_and_matches_analytic_prediction(self):
        x = self.source[rt.FEATURES].iloc[:11].to_numpy(float)
        h, frozen = rt.representations(self.model, self.checkpoint, x)
        features = rt.adaptation_features(h, self.checkpoint)
        targets = np.linspace(10, 70, 8)
        delta = rt.fit_head_delta(features[:8], frozen[:8], targets, .1)
        adapted = rt.update_model_head(self.model, self.checkpoint, delta)
        _, predicted = rt.representations(adapted, self.checkpoint, x)
        np.testing.assert_allclose(predicted, frozen + features @ delta, atol=2e-5, rtol=2e-5)
        for key, tensor in self.model.state_dict().items():
            if not key.startswith("head."):
                self.assertTrue(torch.equal(tensor, adapted.state_dict()[key]), key)
        self.assertTrue(all(not p.requires_grad for p in self.model.parameters()))

    def test_ridge_update_shrinks_toward_pretrained_model(self):
        rng = np.random.default_rng(42)
        f = rng.normal(size=(8, 33))
        logp = np.ones(8)
        y = np.linspace(10, 70, 8)
        small = rt.fit_head_delta(f, logp, y, .01)
        large = rt.fit_head_delta(f, logp, y, 1000)
        self.assertLess(np.linalg.norm(large), np.linalg.norm(small))

    def test_leave_one_event_out_receives_eight_and_never_selection_labels(self):
        rng = np.random.default_rng(1)
        f = rng.normal(size=(8, 33))
        y, p = np.linspace(10, 60, 8), np.ones(8)
        strength, rows, summary = rt.choose_head_strength(f, p, y, [f"adapt_{k}" for k in range(8)])
        self.assertIn(strength, rt.RIDGE_STRENGTHS)
        self.assertEqual(len(rows), 24)
        self.assertTrue(summary.n.eq(8).all())
        self.assertEqual(set(rows.event_key), {f"adapt_{k}" for k in range(8)})
        with self.assertRaisesRegex(ValueError, "eight independent"):
            rt.choose_head_strength(f[:7], p[:7], y[:7], list(range(7)))

    def test_2026_rejected_before_target_columns_are_read(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "reserved.csv"
            pd.DataFrame({"Year": [2026], "observed": ["DO_NOT_READ_LABEL"]}).to_csv(path, index=False)
            original = pd.read_csv
            with patch.object(rt.pd, "read_csv", wraps=original) as spy:
                with self.assertRaisesRegex(ValueError, "Do not supply 2026"):
                    rt.load_events(path)
                self.assertEqual(spy.call_count, 1)
                self.assertEqual(spy.call_args.kwargs["usecols"], ["Year"])

    def test_old_preview_csv_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "old_preview.csv"
            pd.DataFrame({"Year": [2023], "observed": [1]}).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "reviewed policy audit"):
                rt.load_events(path)

    def test_metrics_never_silently_drop_missing_events(self):
        with self.assertRaisesRegex(ValueError, "fully finite"):
            rt.metrics([10, 20, 30], [11, np.nan, 31])

    def test_synthetic_pipeline_with_temp_outputs(self):
        """Exercise actual R/pi conversion, prediction checks, head saving and plots.

        The synthetic event loader bypasses the real-data benchmark guard explicitly.
        Nothing is written to the scientific results or packaged pretrained folder.
        """
        dates = ["2023-05-15", "2023-06-15", "2023-07-18", "2023-08-16",
                 "2024-06-13", "2024-07-22", "2024-08-15", "2024-09-16",
                 "2025-05-12", "2025-07-14", "2025-09-11"]
        years = [2023]*4 + [2024]*4 + [2025]*3
        x = self.source[rt.FEATURES].iloc[:11].to_numpy(float)
        events = pd.DataFrame({
            "SPECTRA_ID": [f"SYNTHETIC_{i}" for i in range(11)], "Year": years,
            "event_key": [f"SYNTHETIC_EVENT_{i}" for i in range(11)],
            "sampling_date": dates, "OWT": self.source.OWT.iloc[:11].to_numpy(),
            "observed": [117.715]*8 + [100.0]*3, "predicted": [45.0]*11,
            "default_wind_only": [False]*4 + [True]*4 + [False]*3,
            "match_time_rule": ["date_only_local_clock_noon_proxy"]*11,
            "hypstar_datetime_UTC": [date + "T09:00:00+00:00" for date in dates],
            "split": ["adaptation_2023_2024"]*8 + ["selection_2025"]*3})
        frame = pd.DataFrame({"SPECTRA_ID": events.SPECTRA_ID,
                              "DateTime": [pd.Timestamp(d).strftime("%m/%d/%Y") + " 09:00" for d in dates]})
        full = np.vstack([np.interp(rt.FULL_WL, rt.WL, row) for row in x])
        frame = pd.concat([frame, pd.DataFrame(full*np.pi, columns=list(map(str, rt.FULL_WL)))], axis=1)
        estimator = RandomForestRegressor(n_estimators=2, random_state=42).fit(
            self.source[rt.FEATURES].to_numpy(float), np.full(len(self.source), 45.0))
        bundle = {"estimator": estimator, "feature_columns": rt.FEATURES, "input_units": "Rrs sr^-1",
                  "target": "Chla", "target_transform": "none", "trained_owt": sorted(rt.TV),
                  "excluded_water_body_groups": ["estonia:lakevortsjarv"],
                  "sklearn_version": rt.sklearn.__version__, "n_training": len(self.source)}
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            frame.to_csv(tmp/"synthetic_spectra.csv", index=False)
            events.to_csv(tmp/"synthetic_events.csv", index=False)
            joblib.dump(bundle, tmp/"synthetic_rf.joblib")
            inputs = rt.selected_hypstar_inputs(tmp/"synthetic_spectra.csv", events, "R")
            np.testing.assert_allclose(inputs, x, rtol=1e-10, atol=1e-14)
            unchanged = rt.selected_hypstar_inputs(tmp/"synthetic_spectra.csv", events, "Rrs")
            np.testing.assert_allclose(unchanged, x*np.pi, rtol=1e-10, atol=1e-14)
            with patch.object(rt, "load_events", return_value=events):
                result = rt.run_transfer(ROOT/"data/candidates_Chla.csv",
                    ROOT/"pretrained/GLORIA_Chla_ResNet_source.pt", tmp/"synthetic_events.csv",
                    tmp/"synthetic_spectra.csv", tmp/"synthetic_rf.joblib", tmp/"temporary_results")
            ev, spectra, predictions, summary, loo, checkpoint = result
            self.assertEqual(len(summary), 5)
            self.assertTrue(summary.n.eq(3).all())
            manifest = json.loads((tmp/"temporary_results/experiment_manifest.json").read_text())
            self.assertFalse(manifest["final_test_labels_read"])
            self.assertEqual(manifest["n_adaptation"], 8)
            self.assertEqual(manifest["n_selection"], 3)
            self.assertEqual(manifest["trainable_head_coefficients"], 33)
            rt.make_plots(ev, spectra, predictions, loo, checkpoint,
                          ROOT/"data/candidates_Chla.csv", tmp/"temporary_results")
            self.assertEqual(len(list((tmp/"temporary_results").glob("*.png"))), 3)
            saved = torch.load(tmp/"temporary_results/HYPSTAR_Chla_ResNet_head_adapted.pt", weights_only=True)
            self.assertEqual(saved["stage"], "hypstar_head_adaptation_2023_2024")
            self.assertFalse(saved["selection_labels_used_in_fit"])
            # Saved source checkpoint remains untouched by adaptation.
            for key, value in self.model.state_dict().items():
                self.assertTrue(torch.equal(value, self.checkpoint["state_dict"][key]))


if __name__ == "__main__":
    unittest.main()
