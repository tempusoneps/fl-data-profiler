from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from fldataprofiler.config import get_module_config
from fldataprofiler.modules.causal_inference import (
    CausalInferenceConfig,
    CausalInferenceModule,
    _audit_structural_roles,
)
from fldataprofiler.registry import get_module
from fldataprofiler.utils import _full_row_mode


class CausalInferenceModuleTests(unittest.TestCase):
    def test_registry_and_default_config(self) -> None:
        for alias in ("causal_inference", "causal", "causality", "dml", "dowhy"):
            mod = get_module(alias)
            self.assertIsInstance(mod, CausalInferenceModule)
            self.assertEqual(mod.name, "causal_inference")

        cfg = get_module_config("causal_inference")
        self.assertEqual(cfg["graph_mode"], "auto")
        self.assertEqual(cfg["estimator"], "causal_forest_dml")
        self.assertEqual(cfg["max_candidates"], 12)

    def test_structural_role_audit_detects_confounders_colliders_mediators(self) -> None:
        dag = nx.DiGraph(
            [
                ("confounder_z", "treatment_x"),
                ("confounder_z", "target_y"),
                ("treatment_x", "mediator_m"),
                ("mediator_m", "target_y"),
                ("treatment_x", "target_y"),
                ("treatment_x", "collider_w"),
                ("target_y", "collider_w"),
                ("target_y", "downstream_d"),
            ]
        )
        roles = _audit_structural_roles(dag, "treatment_x", "target_y")
        self.assertTrue(roles["in_discovered_dag"])
        self.assertFalse(roles["reverse_causality"])
        self.assertEqual(roles["confounders"], ["confounder_z"])
        self.assertEqual(roles["colliders"], ["collider_w"])
        self.assertEqual(roles["mediators"], ["mediator_m"])

        rev_roles = _audit_structural_roles(dag, "downstream_d", "target_y")
        self.assertTrue(rev_roles["reverse_causality"])

    def test_scm_confounder_collider_and_heterogeneous_cate(self) -> None:
        rng = np.random.default_rng(42)
        n = 360
        dates = pd.date_range("2024-01-01", periods=n, freq="5min")
        z = rng.normal(size=n)
        regime = rng.normal(size=n)
        x_causal = 0.5 * z + rng.normal(scale=0.6, size=n)
        x_spurious = 1.8 * z + rng.normal(scale=0.4, size=n)
        y = (
            (1.6 + 1.2 * (regime > 0).astype(float)) * x_causal
            + 1.5 * z
            + rng.normal(scale=0.4, size=n)
        )
        w_collider = 0.8 * x_causal + 0.8 * y + rng.normal(scale=0.3, size=n)

        features_df = pd.DataFrame(
            {
                "Date": dates,
                "z_confounder": z,
                "regime_mod": regime,
                "x_causal": x_causal,
                "x_spurious": x_spurious,
                "w_collider": w_collider,
            }
        )
        labels_df = pd.DataFrame({"Date": dates, "y_return": y})

        dag_edges = (
            ("z_confounder", "x_causal"),
            ("z_confounder", "x_spurious"),
            ("z_confounder", "y_return"),
            ("regime_mod", "y_return"),
            ("x_causal", "y_return"),
            ("x_causal", "w_collider"),
            ("y_return", "w_collider"),
        )
        cfg = CausalInferenceConfig(
            graph_mode="config",
            dag_edges=dag_edges,
            effect_modifiers=("regime_mod",),
            estimator="causal_forest_dml",
            n_estimators=40,
            cv_folds=3,
            max_refute_candidates=4,
            refute_simulations=4,
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            f_csv = tmp_path / "features.csv"
            l_csv = tmp_path / "labels.csv"
            features_df.to_csv(f_csv, index=False)
            labels_df.to_csv(l_csv, index=False)

            mod = CausalInferenceModule(config=cfg, progress=False)
            result = mod.run(f_csv, l_csv, tmp_path / "reports")

            expected_files = {
                "report.md",
                "report.html",
                "summary.json",
                "causal_scores.csv",
                "causal_dag_edges.csv",
                "causal_cate_regimes.csv",
                "causal_effects_comparison.png",
                "causal_dag.png",
            }
            actual_files = {p.name for p in result.artifacts}
            self.assertEqual(expected_files, actual_files)
            for p in result.artifacts:
                self.assertTrue(p.exists(), f"Missing artifact {p}")
                self.assertGreater(p.stat().st_size, 0, f"Empty artifact {p}")

            scores = pd.read_csv(result.report_dir / "causal_scores.csv").set_index("feature")
            # 1. True causal feature recovers positive ATE and protects collider
            causal_row = scores.loc["x_causal"]
            self.assertGreater(float(causal_row["ate"]), 1.0)
            self.assertIn(causal_row["causal_grade"], {"STRONG_CAUSAL", "MODERATE_CAUSAL"})
            self.assertIn("w_collider", str(causal_row["excluded_colliders"]))
            self.assertNotIn("w_collider", str(causal_row["adjustment_set"]))

            # 2. Spurious feature has large naive correlation, but ATE shrinks near 0
            spurious_row = scores.loc["x_spurious"]
            self.assertGreater(abs(float(spurious_row["naive_effect"])), 1.0)
            self.assertLess(abs(float(spurious_row["ate"])), 0.35)
            self.assertIn(spurious_row["causal_grade"], {"CONFOUNDED", "SPURIOUS"})

            # 3. Collider itself flagged as COLLIDER_RISK (downstream of y_return)
            collider_row = scores.loc["w_collider"]
            self.assertTrue(bool(collider_row["reverse_causality"]))
            self.assertEqual(collider_row["causal_grade"], "COLLIDER_RISK")

            # 4. Heterogeneous CATE increases from Q1 (Low regime) to Q4 (High regime)
            cate_df = pd.read_csv(result.report_dir / "causal_cate_regimes.csv")
            x_cate = cate_df[cate_df["feature"] == "x_causal"].set_index("regime_bin")
            self.assertGreater(
                float(x_cate.loc["Q4 (High)", "mean_cate"]),
                float(x_cate.loc["Q1 (Low)", "mean_cate"]),
            )

            # 5. Summary JSON & HTML validity
            summary = json.loads((result.report_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["metadata"]["module"], "causal_inference")
            self.assertGreaterEqual(summary["metadata"]["collider_warnings"], 1)
            html_text = (result.report_dir / "report.html").read_text(encoding="utf-8")
            self.assertIn("Causal Inference Profiling Report", html_text)
            self.assertIn("causal_effects_comparison.png", html_text)

    def test_auto_pcmci_discovery_and_binary_classification_and_full_mode(self) -> None:
        rng = np.random.default_rng(7)
        n = 260
        dates = pd.date_range("2024-01-01", periods=n, freq="5min")
        driver = rng.normal(size=n)
        noise = rng.normal(size=n)
        # Lagged + contemporaneous causal signal into binary target
        logits = np.zeros(n)
        logits[1:] = 1.4 * driver[:-1] + 0.9 * driver[1:]
        probs = 1.0 / (1.0 + np.exp(-logits))
        y_bin = np.where(rng.uniform(size=n) < probs, "up", "down")

        features_df = pd.DataFrame({"Date": dates, "driver": driver, "noise": noise})
        labels_df = pd.DataFrame({"Date": dates, "direction": y_bin})

        cfg = CausalInferenceConfig(
            max_rows=100,
            graph_mode="auto",
            tau_max=1,
            pc_alpha=0.05,
            estimator="linear_dml",
            cv_folds=2,
            max_refute_candidates=2,
            refute_simulations=3,
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            f_csv = tmp_path / "features.csv"
            l_csv = tmp_path / "labels.csv"
            features_df.to_csv(f_csv, index=False)
            labels_df.to_csv(l_csv, index=False)

            mod = CausalInferenceModule(config=cfg, progress=False)
            with _full_row_mode(True):
                result = mod.run(f_csv, l_csv, tmp_path / "reports")

            summary = json.loads((result.report_dir / "summary.json").read_text(encoding="utf-8"))
            # Full mode bypasses max_rows=100 and evaluates all 260 rows
            self.assertEqual(summary["metadata"]["model_rows"], n)

            edges = pd.read_csv(result.report_dir / "causal_dag_edges.csv")
            self.assertGreater(len(edges), 0)
            self.assertTrue((edges["edge_origin"] == "pcmci_plus").any())

            scores = pd.read_csv(result.report_dir / "causal_scores.csv").set_index("feature")
            self.assertEqual(scores.loc["driver", "task"], "classification")
            self.assertGreater(float(scores.loc["driver", "ate"]), 0.05)


if __name__ == "__main__":
    unittest.main()
