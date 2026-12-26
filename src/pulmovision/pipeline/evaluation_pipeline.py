import time

import torch

from pulmovision.config.configuration import (
    ConfigurationManager
)

from pulmovision.components.data_ingestion import (
    DataIngestion
)

from pulmovision.components.data_validation import (
    DataValidation
)

from pulmovision.components.data_transformation import (
    DataTransformation
)

from pulmovision.components.model_comparison import (
    ModelComparison
)

from pulmovision.utils.visualization import (
    EvaluationVisualizer
)


class EvaluationPipeline:

    def __init__(
        self,
        project_root=None,
        generate_plots=True
    ):

        self.config = ConfigurationManager(
            project_root=project_root
        )

        self.logger = self.config.logger

        self.generate_plots = generate_plots

        self.device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

    # =========================================
    # Stage 1 - Data Ingestion
    # =========================================

    def run_data_ingestion(self):

        self.logger.info("=" * 60)
        self.logger.info("STAGE 1: DATA INGESTION")
        self.logger.info("=" * 60)

        ingestion = DataIngestion(
            self.config.get_data_ingestion_config()
        )

        artifact = (
            ingestion.initiate_data_ingestion()
        )

        self.logger.info(
            "Data ingestion completed"
        )

        return artifact

    # =========================================
    # Stage 2 - Data Validation
    # =========================================

    def run_data_validation(
        self,
        ingestion_artifact
    ):

        self.logger.info("=" * 60)
        self.logger.info("STAGE 2: DATA VALIDATION")
        self.logger.info("=" * 60)

        validation = DataValidation(
            self.config.get_data_validation_config(),
            ingestion_artifact
        )

        artifact = (
            validation.initiate_data_validation()
        )

        if not artifact.validation_status:

            raise RuntimeError(
                "Dataset validation failed"
            )

        self.logger.info(
            "Data validation completed"
        )

        return artifact

    # =========================================
    # Stage 3 - Data Transformation
    # =========================================

    def run_data_transformation(
        self,
        ingestion_artifact,
        validation_artifact
    ):

        self.logger.info("=" * 60)
        self.logger.info("STAGE 3: DATA TRANSFORMATION")
        self.logger.info("=" * 60)

        transformation = DataTransformation(
            self.config.get_data_transformation_config(),
            ingestion_artifact,
            validation_artifact
        )

        artifact = (
            transformation.initiate_data_transformation()
        )

        self.logger.info(
            "Data transformation completed"
        )

        return artifact

    # =========================================
    # Stage 4 - Model Comparison
    # =========================================

    def run_model_comparison(
        self,
        transformation_artifact
    ):

        self.logger.info("=" * 60)
        self.logger.info("STAGE 4: MODEL COMPARISON")
        self.logger.info("=" * 60)

        comparison = ModelComparison(
            config=self.config,
            device=self.device
        )

        comparison_df, ranking = comparison.compare(
            val_loader=transformation_artifact.val_loader
        )

        self.logger.info(
            "Model comparison completed"
        )

        return comparison_df, ranking

    # =========================================
    # Stage 5 - Visualization
    # =========================================

    def run_visualization(self):

        self.logger.info("=" * 60)
        self.logger.info("STAGE 5: VISUALIZATION")
        self.logger.info("=" * 60)

        visualizer = EvaluationVisualizer(
            self.config
        )

        plots = visualizer.generate_all()

        self.logger.info(
            f"Generated {len(plots)} plots"
        )

        return plots

    # =========================================
    # Complete Evaluation Pipeline
    # =========================================

    def run(self):

        try:

            start_time = time.perf_counter()

            self.logger.info("=" * 60)

            self.logger.info(
                "STARTING PULMOVISION EVALUATION"
            )

            self.logger.info("=" * 60)

            self.logger.info(
                f"Device: {self.device}"
            )

            if self.device.type == "cuda":

                self.logger.info(
                    f"GPU: {torch.cuda.get_device_name(0)}"
                )

            # Stage 1
            ingestion_artifact = (
                self.run_data_ingestion()
            )

            # Stage 2
            validation_artifact = (
                self.run_data_validation(
                    ingestion_artifact
                )
            )

            # Stage 3
            transformation_artifact = (
                self.run_data_transformation(
                    ingestion_artifact,
                    validation_artifact
                )
            )

            # Stage 4
            comparison_df, ranking = (
                self.run_model_comparison(
                    transformation_artifact
                )
            )

            # Stage 5
            plots = {}

            if self.generate_plots:

                plots = self.run_visualization()

            elapsed_time = (
                time.perf_counter() - start_time
            )

            best_model = ranking.iloc[0]

            self.logger.info(
                "Evaluation pipeline completed successfully"
            )

            self.logger.info(
                f"Best validation model: "
                f"{best_model['model_name']}"
            )

            self.logger.info(
                f"Best stage: "
                f"{best_model['stage']}"
            )

            self.logger.info(
                f"Balanced accuracy: "
                f"{best_model['balanced_accuracy']:.6f}"
            )

            self.logger.info(
                f"Total evaluation time: "
                f"{elapsed_time:.2f} seconds"
            )

            return {

                "comparison": comparison_df,

                "ranking": ranking,

                "best_model": best_model.to_dict(),

                "plots": plots,

                "elapsed_time": elapsed_time
            }

        except Exception:

            self.logger.exception(
                "PulmoVision evaluation pipeline failed"
            )

            raise