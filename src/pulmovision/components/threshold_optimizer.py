import json

import numpy as np
import pandas as pd

from pulmovision.entity.config_entity import (
    ThresholdOptimizationConfig,
    ThresholdOptimizationArtifact
)

from pulmovision.logger import setup_logger

from pulmovision.utils.metrics import (
    MetricsCalculator
)


class ThresholdOptimizer:

    def __init__(
        self,
        config: ThresholdOptimizationConfig
    ):

        self.config = config

        self.logger = setup_logger()

        self.config.output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

    # =========================================
    # Load Validation Predictions
    # =========================================

    def load_predictions(self):

        path = self.config.predictions_path

        if not path.is_file():

            raise FileNotFoundError(
                f"Prediction file missing: {path}"
            )

        self.logger.info(
            f"Loading validation predictions: {path}"
        )

        # Read predictions using default Pandas precision
        predictions = pd.read_csv(path)

        required_columns = [
            "sample_index",
            "true_label",
            "probability"
        ]

        for column in required_columns:

            if column not in predictions.columns:

                raise ValueError(
                    f"Missing prediction column: {column}"
                )

        # Validate dataset
        if predictions.empty:

            raise ValueError(
                "Prediction dataset is empty"
            )

        if predictions[
            required_columns
        ].isnull().any().any():

            raise ValueError(
                "Missing prediction values detected"
            )

        # Validate sample indices
        if predictions[
            "sample_index"
        ].duplicated().any():

            raise ValueError(
                "Duplicate sample indices detected"
            )

        # Validate binary labels
        if not predictions[
            "true_label"
        ].isin([0, 1]).all():

            raise ValueError(
                "Labels must be binary"
            )

        y_true = predictions[
            "true_label"
        ].to_numpy(dtype=np.int64)

        y_prob = predictions[
            "probability"
        ].to_numpy(dtype=np.float64)

        # Validate probability values
        if not np.isfinite(y_prob).all():

            raise ValueError(
                "Non-finite probabilities detected"
            )

        if np.any(
            (y_prob < 0) | (y_prob > 1)
        ):

            raise ValueError(
                "Probabilities must be between 0 and 1"
            )

        # Both classes are required
        if len(np.unique(y_true)) != 2:

            raise ValueError(
                "Both classes are required"
            )

        self.logger.info(
            f"Validation samples: {len(y_true)}"
        )

        self.logger.info(
            f"Positive samples: {np.sum(y_true == 1)}"
        )

        self.logger.info(
            f"Negative samples: {np.sum(y_true == 0)}"
        )

        self.logger.info(
            f"Unique probabilities: "
            f"{len(np.unique(y_prob))}"
        )

        return y_true, y_prob

    # =========================================
    # Generate Candidate Thresholds
    # =========================================

    def generate_thresholds(
        self,
        y_prob
    ):

        if not self.config.use_unique_probabilities:

            raise ValueError(
                "Unique probability search must be enabled"
            )

        y_prob = np.asarray(
            y_prob,
            dtype=np.float64
        )

        if y_prob.ndim != 1 or y_prob.size == 0:

            raise ValueError(
                "Expected a non-empty probability array"
            )

        if not np.isfinite(y_prob).all():

            raise ValueError(
                "Non-finite probabilities detected"
            )

        if np.any(
            (y_prob < 0) | (y_prob > 1)
        ):

            raise ValueError(
                "Probabilities must be between 0 and 1"
            )

        thresholds = np.unique(
            np.concatenate([
                y_prob,
                np.array([
                    0.0,
                    self.config.default_threshold,
                    1.0
                ])
            ])
        )

        self.logger.info(
            f"Candidate thresholds: {len(thresholds)}"
        )

        return thresholds

    # =========================================
    # Safe Division
    # =========================================

    @staticmethod
    def safe_divide(
        numerator,
        denominator
    ):

        numerator = np.asarray(
            numerator,
            dtype=np.float64
        )

        denominator = np.asarray(
            denominator,
            dtype=np.float64
        )

        numerator, denominator = np.broadcast_arrays(
            numerator,
            denominator
        )

        return np.divide(
            numerator,
            denominator,
            out=np.zeros_like(
                numerator,
                dtype=np.float64
            ),
            where=denominator != 0
        )

    # =========================================
    # Calculate Threshold Metrics
    # =========================================

    def calculate_threshold_table(
        self,
        y_true,
        y_prob,
        thresholds
    ):

        y_true = np.asarray(y_true)

        y_prob = np.asarray(
            y_prob,
            dtype=np.float64
        )

        thresholds = np.asarray(
            thresholds,
            dtype=np.float64
        )

        # Validate array dimensions
        if (
            y_true.ndim != 1
            or y_prob.ndim != 1
            or thresholds.ndim != 1
        ):

            raise ValueError(
                "Expected one-dimensional arrays"
            )

        if len(y_true) != len(y_prob):

            raise ValueError(
                "Labels and probabilities must have "
                "the same length"
            )

        if len(y_true) == 0:

            raise ValueError(
                "Input dataset is empty"
            )

        if len(thresholds) == 0:

            raise ValueError(
                "Threshold array is empty"
            )

        if not np.isin(y_true, [0, 1]).all():

            raise ValueError(
                "Labels must be binary"
            )

        if len(np.unique(y_true)) != 2:

            raise ValueError(
                "Both classes are required"
            )

        if (
            not np.isfinite(y_prob).all()
            or np.any((y_prob < 0) | (y_prob > 1))
        ):

            raise ValueError(
                "Invalid probability values"
            )

        if (
            not np.isfinite(thresholds).all()
            or np.any(
                (thresholds < 0) | (thresholds > 1)
            )
        ):

            raise ValueError(
                "Invalid threshold values"
            )

        # Sort scores separately by class
        positive_scores = np.sort(
            y_prob[y_true == 1]
        )

        negative_scores = np.sort(
            y_prob[y_true == 0]
        )

        total_positive = len(positive_scores)

        total_negative = len(negative_scores)

        total_samples = len(y_true)

        # Scores below the threshold are negative
        # Scores equal to the threshold are positive

        fn = np.searchsorted(
            positive_scores,
            thresholds,
            side="left"
        )

        tn = np.searchsorted(
            negative_scores,
            thresholds,
            side="left"
        )

        tp = total_positive - fn

        fp = total_negative - tn

        # Accuracy
        accuracy = (
            (tp + tn) / total_samples
        )

        # Precision
        precision = self.safe_divide(
            tp,
            tp + fp
        )

        # Recall
        recall = self.safe_divide(
            tp,
            tp + fn
        )

        # Specificity
        specificity = self.safe_divide(
            tn,
            tn + fp
        )

        # F1 score
        f1 = self.safe_divide(
            2 * tp,
            2 * tp + fp + fn
        )

        # F2 score
        f2 = self.safe_divide(
            5 * tp,
            5 * tp + fp + 4 * fn
        )

        # Balanced accuracy
        balanced_accuracy = (
            recall + specificity
        ) / 2

        # Youden's J statistic
        youden_j = (
            recall + specificity - 1
        )

        # False positive rate
        fpr = 1 - specificity

        # False negative rate
        fnr = 1 - recall

        # Negative predictive value
        npv = self.safe_divide(
            tn,
            tn + fn
        )

        # Construct threshold table
        threshold_table = pd.DataFrame({

            "threshold": thresholds,

            "accuracy": accuracy,

            "precision": precision,

            "recall": recall,

            "specificity": specificity,

            "f1": f1,

            "f2": f2,

            "balanced_accuracy": balanced_accuracy,

            "youden_j": youden_j,

            "fpr": fpr,

            "fnr": fnr,

            "npv": npv,

            "TP": tp,

            "TN": tn,

            "FP": fp,

            "FN": fn,

            "total_errors": fp + fn,

            "total_samples": total_samples
        })

        return threshold_table

    # =========================================
    # Validate Threshold Table
    # =========================================

    def validate_threshold_table(
        self,
        table
    ):

        if table.empty:

            raise ValueError(
                "Threshold table is empty"
            )

        if not np.isfinite(
            table.to_numpy(dtype=float)
        ).all():

            raise ValueError(
                "Non-finite threshold metrics detected"
            )

        if not table["threshold"].is_unique:

            raise ValueError(
                "Duplicate thresholds detected"
            )

        if not table[
            "threshold"
        ].is_monotonic_increasing:

            raise ValueError(
                "Thresholds must be sorted"
            )

        if not table[
            "threshold"
        ].between(0, 1).all():

            raise ValueError(
                "Threshold values must be between 0 and 1"
            )

        # Recall cannot increase as threshold increases
        if not table[
            "recall"
        ].is_monotonic_decreasing:

            raise ValueError(
                "Recall monotonicity violation"
            )

        # Specificity cannot decrease as threshold increases
        if not table[
            "specificity"
        ].is_monotonic_increasing:

            raise ValueError(
                "Specificity monotonicity violation"
            )

        # Verify confusion matrix counts
        total = (
            table["TP"]
            + table["TN"]
            + table["FP"]
            + table["FN"]
        )

        if not (
            total == table["total_samples"]
        ).all():

            raise ValueError(
                "Confusion matrix count mismatch"
            )

        if not (
            table["total_errors"]
            == table["FP"] + table["FN"]
        ).all():

            raise ValueError(
                "Total error count mismatch"
            )

        self.logger.info(
            "Threshold table validation passed"
        )

    # =========================================
    # Resolve Threshold Ties
    # =========================================

    def resolve_tie(
        self,
        candidates
    ):

        if candidates.empty:

            raise ValueError(
                "No eligible threshold candidates"
            )

        candidates = candidates.copy()

        if (
            self.config.tie_breaker
            != "closest_to_default"
        ):

            raise ValueError(
                "Unsupported tie breaker"
            )

        candidates["distance"] = (
            candidates["threshold"]
            - self.config.default_threshold
        ).abs()

        candidates = candidates.sort_values(

            by=[
                "distance",
                "threshold"
            ],

            ascending=[
                True,
                True
            ]
        )

        selected = candidates.iloc[0].drop(
            labels=["distance"]
        )

        return selected

    # =========================================
    # Select Optimal Threshold
    # =========================================

    def select_threshold(
        self,
        table,
        strategy
    ):

        # Default threshold
        if strategy == "default":

            candidates = table[
                table["threshold"]
                == self.config.default_threshold
            ]

        # Unconstrained optimization
        elif strategy in (
            "youden_j",
            "f1",
            "f2"
        ):

            best_score = table[
                strategy
            ].max()

            candidates = table[
                np.isclose(
                    table[strategy],
                    best_score,
                    rtol=0,
                    atol=1e-12
                )
            ]

        # Recall-constrained optimization
        elif strategy == "recall_constrained":

            eligible = table[
                table["recall"]
                >= self.config.minimum_recall
            ]

            if eligible.empty:

                raise ValueError(
                    "No threshold satisfies "
                    "the minimum recall constraint"
                )

            best_specificity = eligible[
                "specificity"
            ].max()

            candidates = eligible[
                np.isclose(
                    eligible["specificity"],
                    best_specificity,
                    rtol=0,
                    atol=1e-12
                )
            ]

        else:

            raise ValueError(
                f"Unsupported strategy: {strategy}"
            )

        return self.resolve_tie(
            candidates
        )

    # =========================================
    # Compare Optimization Strategies
    # =========================================

    def compare_strategies(
        self,
        threshold_table
    ):

        records = []

        for strategy in self.config.strategies:

            selected = self.select_threshold(
                threshold_table,
                strategy
            )

            record = selected.to_dict()

            record["strategy"] = strategy

            records.append(record)

            self.logger.info(
                f"Strategy: {strategy} | "
                f"Threshold: {selected['threshold']:.8f} | "
                f"Recall: {selected['recall']:.6f} | "
                f"Specificity: "
                f"{selected['specificity']:.6f}"
            )

        comparison = pd.DataFrame(
            records
        )

        integer_columns = [
            "TP",
            "TN",
            "FP",
            "FN",
            "total_errors",
            "total_samples"
        ]

        for column in integer_columns:

            comparison[column] = (
                comparison[column].astype(int)
            )

        columns = [
            "strategy",
            "threshold",
            "accuracy",
            "precision",
            "recall",
            "specificity",
            "f1",
            "f2",
            "balanced_accuracy",
            "youden_j",
            "fpr",
            "fnr",
            "npv",
            "TP",
            "TN",
            "FP",
            "FN",
            "total_errors",
            "total_samples"
        ]

        return comparison[columns]

    # =========================================
    # Verify Selected Metrics
    # =========================================

    def verify_metrics(
        self,
        y_true,
        y_prob,
        selected
    ):

        threshold = float(
            selected["threshold"]
        )

        reference = MetricsCalculator.calculate(
            y_true,
            y_prob,
            threshold=threshold
        )

        metric_names = [
            "accuracy",
            "precision",
            "recall",
            "specificity",
            "f1",
            "balanced_accuracy"
        ]

        for name in metric_names:

            if not np.isclose(
                float(selected[name]),
                float(reference[name]),
                rtol=0,
                atol=1e-8
            ):

                raise ValueError(
                    f"Metric verification failed: {name}"
                )

        for name in ["TP", "TN", "FP", "FN"]:

            if int(selected[name]) != int(
                reference[name]
            ):

                raise ValueError(
                    f"Confusion matrix mismatch: {name}"
                )

        self.logger.info(
            f"Threshold metrics verified: "
            f"{threshold:.8f}"
        )

    # =========================================
    # Convert NumPy Values
    # =========================================

    @staticmethod
    def serialize_metrics(record):

        integer_keys = {
            "TP",
            "TN",
            "FP",
            "FN",
            "total_errors",
            "total_samples"
        }

        output = {}

        for key, value in record.items():

            if key in integer_keys:

                output[key] = int(value)

            elif isinstance(value, np.generic):

                output[key] = value.item()

            else:

                output[key] = value

        return output

    # =========================================
    # Complete Threshold Optimization
    # =========================================

    def optimize(
        self
    ) -> ThresholdOptimizationArtifact:

        self.logger.info(
            "Starting threshold optimization"
        )

        self.logger.info(
            f"Model: {self.config.model_name}"
        )

        self.logger.info(
            f"Stage: {self.config.stage}"
        )

        # Load validation predictions
        y_true, y_prob = self.load_predictions()

        # Generate candidate thresholds
        thresholds = self.generate_thresholds(
            y_prob
        )

        # Calculate threshold table
        threshold_table = (
            self.calculate_threshold_table(
                y_true,
                y_prob,
                thresholds
            )
        )

        # Validate calculated threshold table
        self.validate_threshold_table(
            threshold_table
        )

        # Compare optimization strategies
        strategy_comparison = (
            self.compare_strategies(
                threshold_table
            )
        )

        # Select baseline threshold
        default_row = self.select_threshold(
            threshold_table,
            "default"
        )

        # Select optimized threshold
        selected_row = self.select_threshold(
            threshold_table,
            self.config.selection_strategy
        )

        # Verify default metrics
        self.verify_metrics(
            y_true,
            y_prob,
            default_row
        )

        # Verify optimized metrics when different
        if (
            selected_row["threshold"]
            != default_row["threshold"]
        ):

            self.verify_metrics(
                y_true,
                y_prob,
                selected_row
            )

        default_metrics = self.serialize_metrics(
            default_row.to_dict()
        )

        optimized_metrics = self.serialize_metrics(
            selected_row.to_dict()
        )

        selected_threshold = float(
            selected_row["threshold"]
        )

        # Verify recall constraint
        if (
            self.config.selection_strategy
            == "recall_constrained"
            and optimized_metrics["recall"]
            < self.config.minimum_recall
        ):

            raise ValueError(
                "Selected threshold violates "
                "the minimum recall constraint"
            )

        # =====================================
        # Output Paths
        # =====================================

        threshold_table_path = (
            self.config.output_dir
            / "threshold_table.csv"
        )

        strategy_comparison_path = (
            self.config.output_dir
            / "strategy_comparison.csv"
        )

        selected_threshold_path = (
            self.config.output_dir
            / "selected_threshold.json"
        )

        # =====================================
        # Save Threshold Table
        # =====================================

        threshold_table.to_csv(
            threshold_table_path,
            index=False
        )

        self.logger.info(
            f"Threshold table saved: "
            f"{threshold_table_path}"
        )

        # =====================================
        # Save Strategy Comparison
        # =====================================

        strategy_comparison.to_csv(
            strategy_comparison_path,
            index=False
        )

        self.logger.info(
            f"Strategy comparison saved: "
            f"{strategy_comparison_path}"
        )

        # =====================================
        # Save Selected Threshold
        # =====================================

        summary = {

            "model_name": self.config.model_name,

            "stage": self.config.stage,

            "optimization_split": "validation",

            "default_threshold": (
                self.config.default_threshold
            ),

            "minimum_recall": (
                self.config.minimum_recall
            ),

            "selected_strategy": (
                self.config.selection_strategy
            ),

            "selected_threshold": selected_threshold,

            "candidate_count": len(thresholds),

            "total_samples": len(y_true),

            "positive_samples": int(
                np.sum(y_true == 1)
            ),

            "negative_samples": int(
                np.sum(y_true == 0)
            ),

            "default_metrics": default_metrics,

            "optimized_metrics": optimized_metrics
        }

        with open(
            selected_threshold_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                summary,
                file,
                indent=4,
                allow_nan=False
            )

        self.logger.info(
            f"Selected threshold saved: "
            f"{selected_threshold_path}"
        )

        self.logger.info(
            f"Selected threshold: "
            f"{selected_threshold:.8f}"
        )

        self.logger.info(
            f"Selected strategy: "
            f"{self.config.selection_strategy}"
        )

        self.logger.info(
            f"Optimized recall: "
            f"{optimized_metrics['recall']:.6f}"
        )

        self.logger.info(
            f"Optimized specificity: "
            f"{optimized_metrics['specificity']:.6f}"
        )

        self.logger.info(
            "Threshold optimization completed successfully"
        )

        return ThresholdOptimizationArtifact(

            model_name=self.config.model_name,

            stage=self.config.stage,

            selected_strategy=(
                self.config.selection_strategy
            ),

            selected_threshold=selected_threshold,

            default_metrics=default_metrics,

            optimized_metrics=optimized_metrics,

            threshold_table_path=threshold_table_path,

            strategy_comparison_path=(
                strategy_comparison_path
            ),

            selected_threshold_path=(
                selected_threshold_path
            )
        )