import unittest
import tempfile
from unittest.mock import patch
from pathlib import Path

import numpy as np
import pandas as pd

import app as web_app
from src.data_loader import summarize_dataset
from src.train import _create_unique_run_dir, _make_pipeline, dataset_split_indices


class ResearchPipelineTests(unittest.TestCase):
    def setUp(self):
        labels = ["EI", "IE", "N"] * 20
        sequences = []
        for index in range(len(labels)):
            tail = ("ACGT"[index % 4] * 59) + ("DNRS"[index % 4])
            sequences.append(tail)
        self.frame = pd.DataFrame({
            "id": ["sample-%03d" % index for index in range(len(labels))],
            "class": labels,
            "sequence": sequences,
            "length": [60] * len(labels),
        })

    def test_stratified_split_is_reproducible_and_disjoint(self):
        train_a, test_a = dataset_split_indices(self.frame)
        train_b, test_b = dataset_split_indices(self.frame)

        self.assertEqual(len(train_a), 48)
        self.assertEqual(len(test_a), 12)
        self.assertTrue(np.array_equal(train_a, train_b))
        self.assertTrue(np.array_equal(test_a, test_b))
        self.assertFalse(set(train_a).intersection(test_a))
        self.assertEqual(
            self.frame.iloc[train_a]["class"].value_counts().to_dict(),
            {"EI": 16, "IE": 16, "N": 16},
        )

    def test_pipeline_one_hot_encodes_known_ambiguity_and_ignores_unknown(self):
        known = "A" * 59 + "N"
        unknown = "A" * 59 + "X"
        pipeline = _make_pipeline({
            "n_estimators": 5,
            "max_depth": None,
            "min_samples_split": 2,
            "min_samples_leaf": 1,
            "max_features": "sqrt",
            "class_weight": None,
            "random_state": 42,
            "n_jobs": 1,
        })
        pipeline.fit(
            ["A" * 60, "C" * 60, "G" * 60, "T" * 60],
            ["EI", "IE", "N", "EI"],
        )
        positions = pipeline.named_steps["positions"].transform([known, unknown])
        one_hot = pipeline.named_steps["onehot"].transform(positions)

        self.assertEqual(one_hot.shape, (2, 480))
        self.assertEqual(int(one_hot[0, -8:].sum()), 1)
        self.assertEqual(int(one_hot[1, -8:].sum()), 0)
        self.assertEqual(len(pipeline.predict([unknown])), 1)

    def test_ambiguous_nucleotide_n_is_not_confused_with_class_n(self):
        summary = summarize_dataset(self.frame)

        self.assertEqual(summary["class_distribution"]["N"], 20)
        self.assertEqual(summary["ambiguous_symbol_counts"]["N"], 15)
        self.assertEqual(summary["n_ambiguous_samples"], 60)
        self.assertEqual(summary["ambiguous_samples"][0]["class"], "EI")
        self.assertEqual(
            summary["ambiguous_samples"][0]["positions"],
            [{"position": 60, "symbol": "D"}],
        )

    def test_report_export_uses_latest_research_results_not_legacy_metrics(self):
        result = {
            "dataset": {
                "fingerprint": "research-fingerprint",
                "summary": {
                    "n_samples": 60,
                    "n_attributes": 60,
                    "sequence_length": 60,
                    "n_classes": 3,
                    "class_distribution": {"EI": 20, "IE": 20, "N": 20},
                },
            },
            "split": {
                "n_train": 48,
                "n_test": 12,
                "n_total": 60,
                "test_size": 0.2,
                "random_state": 42,
                "strategy": "Stratified train_test_split",
            },
            "preprocessing": {
                "pipeline": ["DNASequenceToPositions", "OneHotEncoder", "RandomForestClassifier"],
                "one_hot_handle_unknown": "ignore",
            },
            "candidate_results": [{
                "name": "RF Baseline",
                "accuracy_mean": 0.8,
                "f1_macro_mean": 0.75,
                "f1_macro_std": 0.02,
                "f1_macro_by_fold": [0.7, 0.8],
                "cv_runtime_s": 1.2,
            }],
            "best_configuration": {
                "name": "RF Baseline",
                "params": {"n_estimators": 100},
                "f1_macro_mean": 0.75,
                "f1_macro_std": 0.02,
            },
            "evaluation": {
                "accuracy": 0.875,
                "precision_macro": 0.87,
                "recall_macro": 0.86,
                "f1_macro": 0.85,
                "precision_weighted": 0.88,
                "recall_weighted": 0.875,
                "f1_weighted": 0.87,
                "labels": ["EI", "IE", "N"],
                "confusion_matrix": [[4, 0, 0], [0, 4, 0], [0, 1, 3]],
                "per_class": {
                    "EI": {"precision": 1.0, "recall": 1.0, "f1": 1.0},
                    "IE": {"precision": 0.8, "recall": 1.0, "f1": 0.89},
                    "N": {"precision": 1.0, "recall": 0.75, "f1": 0.86},
                },
                "classification_report": "research classification report",
            },
            "ambiguous_analysis": {
                "n_ambiguous_test_samples": 2,
                "n_correct": 1,
                "n_incorrect": 1,
                "accuracy": 0.5,
                "exploratory_note": "Exploratory subset only.",
            },
            "runtime": {"total_s": 3.4},
        }
        with patch.object(
            web_app.database,
            "get_latest_research_run",
            return_value={"id": 7, "results": result},
        ), patch.object(
            web_app,
            "load_metrics",
            return_value={"accuracy": 0.01},
        ):
            response = web_app.app.test_client().get("/api/report/download")

        report = response.get_data(as_text=True)
        self.assertEqual(response.status_code, 200)
        self.assertIn("0.8750", report)
        self.assertIn("research classification report", report)
        self.assertNotIn("0.0100", report)

    def test_run_artifact_directory_does_not_overwrite_existing_runs(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            runs_dir = Path(temp_dir)
            (runs_dir / "run_001").mkdir()
            (runs_dir / "run_002").mkdir()
            with patch("src.train.RUNS_DIR", runs_dir):
                created = _create_unique_run_dir(1)

            self.assertEqual(created.name, "run_003")
            self.assertTrue((runs_dir / "run_001").is_dir())
            self.assertTrue((runs_dir / "run_002").is_dir())


if __name__ == "__main__":
    unittest.main()
