import json

import numpy as np
import pandas as pd

from pulmovision.utils.metrics import MetricsCalculator


class GeneralizationAnalysis:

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
        "validation": 524,
        "official_test": 624,
        "unique_test": 621
    }

    def __init__(self, config):

        self.config = config
        self.logger = config.logger

        self.artifacts_dir = (
            config.project_root
            / config.config["artifacts"]["root_dir"]
        )

        self.final_dir = (
            self.artifacts_dir
            / "final_evaluation"
        )

        self.output_dir = (
            self.final_dir
            / "generalization"
        )

        self.summary_path = (
            self.final_dir
            / "final_evaluation_summary.json"
        )

        self.summary = self.load_summary()

        self.model_name = self.summary["model_name"]
        self.stage = self.summary["stage"]

        self.threshold = float(
            self.summary["selected_threshold"]
        )

        self.prediction_paths = {
            "validation": (
                self.artifacts_dir
                / "evaluation"
                / self.model_name
                / self.stage
                / "predictions"
                / "validation_predictions.csv"
            ),
            "official_test": (
                self.final_dir
                / "predictions"
                / "official_test_predictions.csv"
            ),
            "unique_test": (
                self.final_dir
                / "predictions"
                / "unique_test_predictions.csv"
            )
        }

    def load_summary(self):

        if not self.summary_path.is_file():

            raise FileNotFoundError(
                f"Missing summary: {self.summary_path}"
            )

        with self.summary_path.open(
            "r",
            encoding="utf-8"
        ) as file:

            summary = json.load(file)

        required_keys = {
            "model_name",
            "stage",
            "selected_threshold",
            "selection_split",
            "checkpoint_epoch",
            "validation_metrics",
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
                "Selection must be based on validation data"
            )

        if not 0 <= summary["selected_threshold"] <= 1:

            raise ValueError(
                "Invalid selected threshold"
            )

        return summary

    def load_predictions(self, split):

        if split not in self.prediction_paths:

            raise ValueError(
                f"Unsupported split: {split}"
            )

        path = self.prediction_paths[split]

        if not path.is_file():

            raise FileNotFoundError(
                f"Missing predictions: {path}"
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
                f"Missing columns: {missing}"
            )

        if len(df) != self.EXPECTED_SIZES[split]:

            raise ValueError(
                f"Invalid sample count for {split}"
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

        for column in ("true_label", "predicted_label"):

            if not df[column].isin([0, 1]).all():

                raise ValueError(
                    f"Invalid values in {column}"
                )

        if df["true_label"].nunique() != 2:

            raise ValueError(
                "Both classes must be present"
            )

        probabilities = df["probability"].to_numpy(
            dtype=float
        )

        logits = df["logit"].to_numpy(
            dtype=float
        )

        if not np.isfinite(probabilities).all():

            raise ValueError(
                "Non-finite probabilities detected"
            )

        if not np.isfinite(logits).all():

            raise ValueError(
                "Non-finite logits detected"
            )

        if np.any(
            (probabilities < 0)
            | (probabilities > 1)
        ):

            raise ValueError(
                "Probabilities must be between 0 and 1"
            )

        expected = (
            probabilities >= self.threshold
        ).astype(int)

        if not np.array_equal(
            expected,
            df["predicted_label"].to_numpy()
        ):

            raise ValueError(
                "Predictions disagree with frozen threshold"
            )

        expected_correct = (
            expected == df["true_label"].to_numpy()
        )

        if not np.array_equal(
            expected_correct,
            df["correct"].to_numpy()
        ):

            raise ValueError(
                "Incorrect correctness indicators"
            )

        self.logger.info(
            f"Loaded {split}: {len(df)} predictions"
        )

        return df

    def verify_metrics(self, split, df):

        metrics = MetricsCalculator.calculate(
            df["true_label"].to_numpy(),
            df["probability"].to_numpy(),
            threshold=self.threshold
        )

        reference = self.summary[f"{split}_metrics"]

        if reference["threshold"] != self.threshold:

            raise ValueError(
                f"Threshold mismatch: {split}"
            )

        for metric in self.METRICS:

            if not np.isclose(
                metrics[metric],
                reference[metric],
                atol=1e-8,
                rtol=0
            ):

                raise ValueError(
                    f"Metric mismatch: {split} | {metric}"
                )

        for key in (
            "TP", "TN", "FP", "FN", "total_samples"
        ):

            if metrics[key] != reference[key]:

                raise ValueError(
                    f"Count mismatch: {split} | {key}"
                )

        self.logger.info(
            f"Metrics verified: {split}"
        )

        return metrics

    def calculate_generalization_gap(self, metrics):

        rows = []

        validation = metrics["validation"]

        for split in ("official_test", "unique_test"):

            test = metrics[split]

            for metric in self.METRICS:

                validation_value = float(
                    validation[metric]
                )

                test_value = float(
                    test[metric]
                )

                gap = validation_value - test_value

                rows.append({
                    "split": split,
                    "metric": metric,
                    "validation": validation_value,
                    "test": test_value,
                    "gap": gap,
                    "gap_percentage_points": gap * 100
                })

        return pd.DataFrame(rows)

    def analyze_class_distribution(self, datasets):

        rows = []

        for split, df in datasets.items():

            total = len(df)

            normal = int(
                (df["true_label"] == 0).sum()
            )

            pneumonia = int(
                (df["true_label"] == 1).sum()
            )

            rows.append({
                "split": split,
                "total_samples": total,
                "normal_count": normal,
                "pneumonia_count": pneumonia,
                "normal_prevalence": normal / total,
                "pneumonia_prevalence": pneumonia / total,
                "positive_negative_ratio": pneumonia / normal
            })

        return pd.DataFrame(rows)

    def analyze_probability_distribution(
        self,
        datasets
    ):

        rows = []

        for split, df in datasets.items():

            for label, class_name in (
                (0, "Normal"),
                (1, "Pneumonia")
            ):

                values = df.loc[
                    df["true_label"] == label,
                    "probability"
                ].to_numpy(dtype=float)

                rows.append({
                    "split": split,
                    "class_name": class_name,
                    "true_label": label,
                    "count": len(values),
                    "mean": float(np.mean(values)),
                    "std": float(np.std(values, ddof=1)),
                    "minimum": float(np.min(values)),
                    "q25": float(np.percentile(values, 25)),
                    "median": float(np.median(values)),
                    "q75": float(np.percentile(values, 75)),
                    "maximum": float(np.max(values))
                })

        return pd.DataFrame(rows)

    def analyze_errors(self, metrics):

        rows = []

        for split, values in metrics.items():

            tp = int(values["TP"])
            tn = int(values["TN"])
            fp = int(values["FP"])
            fn = int(values["FN"])

            total = tp + tn + fp + fn

            rows.append({
                "split": split,
                "TP": tp,
                "TN": tn,
                "FP": fp,
                "FN": fn,
                "total_errors": fp + fn,
                "error_rate": (fp + fn) / total,
                "false_positive_rate": fp / (fp + tn),
                "false_negative_rate": fn / (fn + tp)
            })

        return pd.DataFrame(rows)

    def extract_misclassified_samples(
        self,
        datasets
    ):

        frames = []

        for split, df in datasets.items():

            errors = df.loc[
                df["true_label"] != df["predicted_label"]
            ].copy()

            errors.insert(0, "split", split)

            errors["error_type"] = np.where(
                errors["true_label"] == 0,
                "FP",
                "FN"
            )

            errors["predicted_class_score"] = np.where(
                errors["predicted_label"] == 1,
                errors["probability"],
                1 - errors["probability"]
            )

            frames.append(errors)

        combined = pd.concat(
            frames,
            ignore_index=True
        )

        return combined.sort_values(
            by=["split", "predicted_class_score"],
            ascending=[True, False]
        ).reset_index(drop=True)

    def save_results(self, results):

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        for name, dataframe in results.items():

            path = self.output_dir / f"{name}.csv"

            dataframe.to_csv(
                path,
                index=False
            )

            self.logger.info(
                f"Saved: {path}"
            )

        report = {
            "model_name": self.model_name,
            "stage": self.stage,
            "checkpoint_epoch": self.summary[
                "checkpoint_epoch"
            ],
            "selected_threshold": self.threshold,
            "gap_definition": "validation_minus_test",
            "analysis_type": "descriptive",
            "generalization_gap": results[
                "generalization_gap"
            ].to_dict(orient="records"),
            "class_distribution": results[
                "class_distribution"
            ].to_dict(orient="records"),
            "probability_distribution": results[
                "probability_distribution"
            ].to_dict(orient="records"),
            "error_analysis": results[
                "error_analysis"
            ].to_dict(orient="records")
        }

        report_path = (
            self.output_dir
            / "generalization_report.json"
        )

        with report_path.open(
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                report,
                file,
                indent=4,
                allow_nan=False
            )

        self.logger.info(
            f"Generalization report saved: {report_path}"
        )

    def run(self):

        self.logger.info(
            "Starting generalization analysis"
        )

        datasets = {}
        metrics = {}

        for split in self.prediction_paths:

            df = self.load_predictions(split)

            datasets[split] = df

            metrics[split] = self.verify_metrics(
                split,
                df
            )

        results = {
            "generalization_gap": (
                self.calculate_generalization_gap(metrics)
            ),
            "class_distribution": (
                self.analyze_class_distribution(datasets)
            ),
            "probability_distribution": (
                self.analyze_probability_distribution(
                    datasets
                )
            ),
            "error_analysis": (
                self.analyze_errors(metrics)
            ),
            "misclassified_samples": (
                self.extract_misclassified_samples(
                    datasets
                )
            )
        }

        self.save_results(results)

        self.logger.info(
            "Generalization analysis completed successfully"
        )

        return results