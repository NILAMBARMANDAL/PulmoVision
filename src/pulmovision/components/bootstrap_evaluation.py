import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score
)


class BootstrapEvaluation:

    METRICS = (
        "accuracy",
        "precision",
        "recall",
        "specificity",
        "f1",
        "balanced_accuracy",
        "auc",
        "average_precision"
    )

    EXPECTED_SIZES = {
        "official_test": 624,
        "unique_test": 621
    }

    def __init__(
        self,
        config,
        n_bootstrap=2000,
        confidence_level=0.95,
        seed=42
    ):

        if not isinstance(n_bootstrap, int) or n_bootstrap < 2:
            raise ValueError(
                "n_bootstrap must be an integer of at least 2"
            )

        if not 0 < confidence_level < 1:
            raise ValueError(
                "Confidence level must be between 0 and 1"
            )

        self.config = config
        self.logger = config.logger

        self.n_bootstrap = n_bootstrap
        self.confidence_level = confidence_level
        self.seed = seed

        self.root_dir = (
            config.project_root
            / config.config["artifacts"]["root_dir"]
            / "final_evaluation"
        )

        self.predictions_dir = (
            self.root_dir / "predictions"
        )

        self.output_dir = (
            self.root_dir / "bootstrap"
        )

        self.summary_path = (
            self.root_dir
            / "final_evaluation_summary.json"
        )

        self.summary = self.load_summary()

        self.threshold = float(
            self.summary["selected_threshold"]
        )

        if not 0 <= self.threshold <= 1:
            raise ValueError("Invalid selected threshold")

    def load_summary(self):

        if not self.summary_path.is_file():
            raise FileNotFoundError(
                f"Summary missing: {self.summary_path}"
            )

        with self.summary_path.open(
            "r", encoding="utf-8"
        ) as file:

            summary = json.load(file)

        required_keys = {
            "model_name",
            "stage",
            "checkpoint_epoch",
            "selected_threshold",
            "selection_split",
            "official_test_metrics",
            "unique_test_metrics"
        }

        missing = required_keys - summary.keys()

        if missing:
            raise ValueError(
                f"Missing summary keys: {missing}"
            )

        if summary["selection_split"] != "validation":
            raise ValueError(
                "Model selection must use validation data"
            )

        return summary

    def load_predictions(self, split):

        if split not in self.EXPECTED_SIZES:
            raise ValueError(
                f"Unsupported split: {split}"
            )

        path = (
            self.predictions_dir
            / f"{split}_predictions.csv"
        )

        if not path.is_file():
            raise FileNotFoundError(
                f"Predictions missing: {path}"
            )

        df = pd.read_csv(path)

        required_columns = {
            "sample_index",
            "true_label",
            "predicted_label",
            "probability",
            "logit",
            "correct"
        }

        missing = required_columns - set(df.columns)

        if missing:
            raise ValueError(
                f"Missing prediction columns: {missing}"
            )

        expected_size = self.EXPECTED_SIZES[split]

        if len(df) != expected_size:
            raise ValueError(
                f"Expected {expected_size} samples, "
                f"received {len(df)}"
            )

        if df[list(required_columns)].isnull().any().any():
            raise ValueError(
                "Missing prediction values detected"
            )

        if not np.array_equal(
            df["sample_index"].to_numpy(),
            np.arange(len(df))
        ):
            raise ValueError(
                "Invalid sample index sequence"
            )

        if not df["true_label"].isin([0, 1]).all():
            raise ValueError("Invalid true labels")

        if not df["predicted_label"].isin([0, 1]).all():
            raise ValueError("Invalid predicted labels")

        labels = df["true_label"].to_numpy(dtype=int)

        probabilities = df["probability"].to_numpy(
            dtype=float
        )

        logits = df["logit"].to_numpy(dtype=float)

        if not np.isfinite(logits).all():
            raise ValueError("Non-finite logits")

        if not np.isfinite(probabilities).all():
            raise ValueError("Non-finite probabilities")

        if np.any(
            (probabilities < 0) | (probabilities > 1)
        ):
            raise ValueError(
                "Probabilities must be between 0 and 1"
            )

        if len(np.unique(labels)) != 2:
            raise ValueError(
                "Both classes must be present"
            )

        expected_predictions = (
            probabilities >= self.threshold
        ).astype(int)

        if not np.array_equal(
            expected_predictions,
            df["predicted_label"].to_numpy()
        ):
            raise ValueError(
                "Predictions disagree with frozen threshold"
            )

        if not np.array_equal(
            labels == expected_predictions,
            df["correct"].to_numpy()
        ):
            raise ValueError(
                "Incorrect correctness indicators"
            )

        self.logger.info(
            f"Verified {split}: {len(df)} samples"
        )

        return labels, probabilities

    @staticmethod
    def safe_divide(numerator, denominator):

        if denominator == 0:
            return 0.0

        return float(numerator / denominator)

    def calculate_metrics(self, labels, probabilities):

        predictions = (
            probabilities >= self.threshold
        ).astype(int)

        tp = int(np.sum(
            (labels == 1) & (predictions == 1)
        ))

        tn = int(np.sum(
            (labels == 0) & (predictions == 0)
        ))

        fp = int(np.sum(
            (labels == 0) & (predictions == 1)
        ))

        fn = int(np.sum(
            (labels == 1) & (predictions == 0)
        ))

        accuracy = self.safe_divide(
            tp + tn, len(labels)
        )

        precision = self.safe_divide(
            tp, tp + fp
        )

        recall = self.safe_divide(
            tp, tp + fn
        )

        specificity = self.safe_divide(
            tn, tn + fp
        )

        f1 = self.safe_divide(
            2 * tp,
            2 * tp + fp + fn
        )

        balanced_accuracy = (
            recall + specificity
        ) / 2

        auc = roc_auc_score(
            labels, probabilities
        )

        average_precision = average_precision_score(
            labels, probabilities
        )

        return {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "specificity": specificity,
            "f1": f1,
            "balanced_accuracy": balanced_accuracy,
            "auc": float(auc),
            "average_precision": float(average_precision),
            "TP": tp,
            "TN": tn,
            "FP": fp,
            "FN": fn
        }

    def verify_metrics(self, split, metrics):

        reference = self.summary[f"{split}_metrics"]

        for key in (
            "model_name",
            "stage",
            "checkpoint_epoch"
        ):
            if reference[key] != self.summary[key]:
                raise ValueError(
                    f"Model metadata mismatch: {key}"
                )

        if reference["split"] != split:
            raise ValueError("Split mismatch")

        if reference["threshold"] != self.threshold:
            raise ValueError("Threshold mismatch")

        if reference["total_samples"] != self.EXPECTED_SIZES[split]:
            raise ValueError("Sample count mismatch")

        for metric in self.METRICS:

            if not np.isclose(
                metrics[metric],
                reference[metric],
                atol=1e-8,
                rtol=0
            ):
                raise ValueError(
                    f"{split} metric mismatch: {metric}. "
                    f"Calculated={metrics[metric]}, "
                    f"Expected={reference[metric]}"
                )

        for key in ("TP", "TN", "FP", "FN"):

            if metrics[key] != reference[key]:
                raise ValueError(
                    f"Confusion matrix mismatch: {key}"
                )

        self.logger.info(
            f"Original metrics verified: {split}"
        )

    def bootstrap(self, split, labels, probabilities):

        split_id = {
            "official_test": 0,
            "unique_test": 1
        }[split]

        rng = np.random.default_rng(
            np.random.SeedSequence(
                [self.seed, split_id]
            )
        )

        positive_indices = np.flatnonzero(
            labels == 1
        )

        negative_indices = np.flatnonzero(
            labels == 0
        )

        results = {
            metric: np.empty(
                self.n_bootstrap, dtype=float
            )
            for metric in self.METRICS
        }

        self.logger.info(
            f"Starting {self.n_bootstrap} bootstrap "
            f"iterations for {split}"
        )

        for iteration in range(self.n_bootstrap):

            sampled_positive = rng.choice(
                positive_indices,
                size=len(positive_indices),
                replace=True
            )

            sampled_negative = rng.choice(
                negative_indices,
                size=len(negative_indices),
                replace=True
            )

            sampled_indices = np.concatenate(
                [sampled_positive, sampled_negative]
            )

            sampled_metrics = self.calculate_metrics(
                labels[sampled_indices],
                probabilities[sampled_indices]
            )

            for metric in self.METRICS:

                results[metric][iteration] = (
                    sampled_metrics[metric]
                )

            if (iteration + 1) % 500 == 0:

                self.logger.info(
                    f"{split}: {iteration + 1}/"
                    f"{self.n_bootstrap} completed"
                )

        return pd.DataFrame(results)

    def calculate_intervals(
        self,
        split,
        original_metrics,
        distribution
    ):

        alpha = 1 - self.confidence_level

        lower_percentile = 100 * alpha / 2

        upper_percentile = 100 * (1 - alpha / 2)

        rows = []

        for metric in self.METRICS:

            values = distribution[metric].to_numpy()

            lower, upper = np.percentile(
                values,
                [lower_percentile, upper_percentile]
            )

            rows.append({
                "split": split,
                "metric": metric,
                "estimate": original_metrics[metric],
                "bootstrap_mean": float(np.mean(values)),
                "standard_error": float(
                    np.std(values, ddof=1)
                ),
                "ci_lower": float(lower),
                "ci_upper": float(upper),
                "ci_width": float(upper - lower),
                "confidence_level": self.confidence_level,
                "iterations": self.n_bootstrap
            })

        return pd.DataFrame(rows)

    def run(self):

        verified_data = {}

        # Verify both splits before generating outputs.
        for split in self.EXPECTED_SIZES:

            labels, probabilities = (
                self.load_predictions(split)
            )

            original_metrics = self.calculate_metrics(
                labels, probabilities
            )

            self.verify_metrics(
                split, original_metrics
            )

            verified_data[split] = (
                labels,
                probabilities,
                original_metrics
            )

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        all_intervals = []

        for split, data in verified_data.items():

            labels, probabilities, original_metrics = data

            distribution = self.bootstrap(
                split, labels, probabilities
            )

            intervals = self.calculate_intervals(
                split,
                original_metrics,
                distribution
            )

            distribution.to_csv(
                self.output_dir
                / f"{split}_bootstrap_distribution.csv",
                index=False
            )

            all_intervals.append(intervals)

        combined = pd.concat(
            all_intervals,
            ignore_index=True
        )

        combined.to_csv(
            self.output_dir / "confidence_intervals.csv",
            index=False
        )

        report = {
            "model_name": self.summary["model_name"],
            "stage": self.summary["stage"],
            "checkpoint_epoch": self.summary["checkpoint_epoch"],
            "threshold": self.threshold,
            "method": "stratified_percentile_bootstrap",
            "sampling_unit": "image",
            "iterations": self.n_bootstrap,
            "confidence_level": self.confidence_level,
            "seed": self.seed,
            "results": combined.to_dict(orient="records")
        }

        with (
            self.output_dir / "bootstrap_summary.json"
        ).open("w", encoding="utf-8") as file:

            json.dump(
                report,
                file,
                indent=4,
                allow_nan=False
            )

        self.logger.info(
            "Bootstrap evaluation completed successfully"
        )

        return combined