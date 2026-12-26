import time

import pandas as pd

from pulmovision.config.configuration import (
    ConfigurationManager
)

from pulmovision.components.threshold_optimizer import (
    ThresholdOptimizer
)

from pulmovision.utils.threshold_visualization import (
    ThresholdVisualizer
)


class ThresholdOptimizationPipeline:

    def __init__(
        self,
        model_name="resnet18",
        stage="fine_tuned",
        generate_plots=True,
        project_root=None
    ):

        self.config = ConfigurationManager(
            project_root=project_root
        )

        self.logger = self.config.logger

        self.generate_plots = generate_plots

        self.threshold_config = (
            self.config.get_threshold_optimization_config(
                model_name,
                stage
            )
        )

        self.model_name = (
            self.threshold_config.model_name
        )

        self.stage = (
            self.threshold_config.stage
        )

    # =========================================
    # Stage 1 - Verify Validation Predictions
    # =========================================

    def verify_predictions(self):

        self.logger.info("=" * 60)

        self.logger.info(
            "STAGE 1: VALIDATION PREDICTION VERIFICATION"
        )

        self.logger.info("=" * 60)

        path = self.threshold_config.predictions_path

        if not path.is_file():

            raise FileNotFoundError(
                f"Validation predictions missing: {path}. "
                "Run python evaluate.py first."
            )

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

        expected_samples = (
            self.config
            .get_data_validation_config()
            .expected_val_size
        )

        if len(predictions) != expected_samples:

            raise ValueError(
                f"Expected {expected_samples} samples, "
                f"received {len(predictions)}"
            )

        if not predictions[
            "sample_index"
        ].is_unique:

            raise ValueError(
                "Duplicate sample indices detected"
            )

        if not predictions[
            "true_label"
        ].isin([0, 1]).all():

            raise ValueError(
                "Invalid validation labels"
            )

        if not predictions[
            "probability"
        ].between(0, 1).all():

            raise ValueError(
                "Invalid probabilities detected"
            )

        self.logger.info(
            f"Validation samples: {len(predictions)}"
        )

        self.logger.info(
            f"Normal samples: "
            f"{(predictions['true_label'] == 0).sum()}"
        )

        self.logger.info(
            f"Pneumonia samples: "
            f"{(predictions['true_label'] == 1).sum()}"
        )

        self.logger.info(
            "Validation predictions verified successfully"
        )

    # =========================================
    # Stage 2 - Threshold Optimization
    # =========================================

    def run_threshold_optimization(self):

        self.logger.info("=" * 60)

        self.logger.info(
            "STAGE 2: THRESHOLD OPTIMIZATION"
        )

        self.logger.info("=" * 60)

        optimizer = ThresholdOptimizer(
            self.threshold_config
        )

        artifact = optimizer.optimize()

        self.logger.info(
            f"Selected threshold: "
            f"{artifact.selected_threshold:.8f}"
        )

        self.logger.info(
            f"Selected strategy: "
            f"{artifact.selected_strategy}"
        )

        return artifact

    # =========================================
    # Stage 3 - Visualization
    # =========================================

    def run_visualization(self):

        self.logger.info("=" * 60)

        self.logger.info(
            "STAGE 3: THRESHOLD VISUALIZATION"
        )

        self.logger.info("=" * 60)

        visualizer = ThresholdVisualizer(
            self.threshold_config
        )

        plots = visualizer.generate_all()

        self.logger.info(
            f"Generated {len(plots)} threshold plots"
        )

        return plots

    # =========================================
    # Stage 4 - Artifact Verification
    # =========================================

    def verify_artifacts(
        self,
        artifact,
        plots
    ):

        self.logger.info("=" * 60)

        self.logger.info(
            "STAGE 4: ARTIFACT VERIFICATION"
        )

        self.logger.info("=" * 60)

        required_files = [
            artifact.threshold_table_path,
            artifact.strategy_comparison_path,
            artifact.selected_threshold_path
        ]

        for path in required_files:

            if not path.is_file():

                raise FileNotFoundError(
                    f"Missing output artifact: {path}"
                )

            if path.stat().st_size == 0:

                raise ValueError(
                    f"Empty output artifact: {path}"
                )

        if self.generate_plots:

            if len(plots) != 4:

                raise ValueError(
                    "Expected four threshold plots"
                )

            for name, path in plots.items():

                if (
                    not path.is_file()
                    or path.stat().st_size == 0
                ):

                    raise FileNotFoundError(
                        f"Missing or empty plot: {name}"
                    )

        comparison = pd.read_csv(
            artifact.strategy_comparison_path
        )

        if len(comparison) != len(
            self.threshold_config.strategies
        ):

            raise ValueError(
                "Incorrect strategy count"
            )

        if set(comparison["strategy"]) != set(
            self.threshold_config.strategies
        ):

            raise ValueError(
                "Optimization strategy mismatch"
            )

        if not 0 <= artifact.selected_threshold <= 1:

            raise ValueError(
                "Invalid selected threshold"
            )

        if (
            artifact.selected_strategy
            == "recall_constrained"
        ):

            if (
                artifact.optimized_metrics["recall"]
                < self.threshold_config.minimum_recall
            ):

                raise ValueError(
                    "Minimum recall constraint violated"
                )

        self.logger.info(
            "All threshold artifacts verified"
        )

        return comparison

    # =========================================
    # Complete Threshold Pipeline
    # =========================================

    def run(self):

        try:

            start_time = time.perf_counter()

            self.logger.info("=" * 60)

            self.logger.info(
                "STARTING THRESHOLD OPTIMIZATION PIPELINE"
            )

            self.logger.info("=" * 60)

            self.logger.info(
                f"Model: {self.model_name}"
            )

            self.logger.info(
                f"Stage: {self.stage}"
            )

            self.logger.info(
                f"Default threshold: "
                f"{self.threshold_config.default_threshold}"
            )

            self.logger.info(
                f"Minimum recall: "
                f"{self.threshold_config.minimum_recall}"
            )

            # Stage 1
            self.verify_predictions()

            # Stage 2
            artifact = (
                self.run_threshold_optimization()
            )

            # Stage 3
            plots = {}

            if self.generate_plots:

                plots = self.run_visualization()

            # Stage 4
            comparison = self.verify_artifacts(
                artifact,
                plots
            )

            elapsed_time = (
                time.perf_counter() - start_time
            )

            self.logger.info(
                "Threshold optimization pipeline "
                "completed successfully"
            )

            self.logger.info(
                f"Selected threshold: "
                f"{artifact.selected_threshold:.8f}"
            )

            self.logger.info(
                f"Execution time: "
                f"{elapsed_time:.2f} seconds"
            )

            return {

                "artifact": artifact,

                "comparison": comparison,

                "plots": plots,

                "elapsed_time": elapsed_time
            }

        except Exception:

            self.logger.exception(
                "Threshold optimization pipeline failed"
            )

            raise