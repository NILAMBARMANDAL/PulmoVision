import argparse
import hashlib
import json
import subprocess
import time

import numpy as np
import pandas as pd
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

from pulmovision.components.final_evaluation import (
    FinalEvaluation
)


# =========================================
# Command-Line Arguments
# =========================================

def parse_arguments():

    parser = argparse.ArgumentParser(
        description=(
            "PulmoVision final held-out test evaluation"
        )
    )

    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify model and dataset without inference"
    )

    return parser.parse_args()


# =========================================
# Verify Frozen Selection Checksum
# =========================================

def verify_selection_checksum(
    config,
    selection_path
):

    checksum_path = (
        config.project_root
        / "config"
        / "selection"
        / "final_model_selection.sha256"
    )

    if not checksum_path.is_file():

        raise FileNotFoundError(
            "Selection checksum file missing"
        )

    if not selection_path.is_file():

        raise FileNotFoundError(
            "Frozen selection record missing"
        )

    expected_hash = checksum_path.read_text(
        encoding="ascii"
    ).strip().lower()

    # Read checksum from the original selection commit
    committed_hash = subprocess.check_output(
        [
            "git",
            "show",
            "cad95b4:config/selection/"
            "final_model_selection.sha256"
        ],
        cwd=config.project_root,
        text=True
    ).strip().lower()

    if expected_hash != committed_hash:

        raise ValueError(
            "Checksum file differs from the "
            "original model selection commit"
        )

    actual_hash = hashlib.sha256(
        selection_path.read_bytes()
    ).hexdigest()

    if actual_hash != committed_hash:

        raise ValueError(
            "Frozen model selection has changed"
        )

    print("\nSelection checksum verified successfully")

    print(f"SHA-256: {actual_hash}")


# =========================================
# Prepare Datasets
# =========================================

def prepare_data(config):

    logger = config.logger

    # Data ingestion
    logger.info("=" * 60)
    logger.info("STAGE 1: DATA INGESTION")
    logger.info("=" * 60)

    ingestion = DataIngestion(
        config.get_data_ingestion_config()
    )

    ingestion_artifact = (
        ingestion.initiate_data_ingestion()
    )

    # Data validation
    logger.info("=" * 60)
    logger.info("STAGE 2: DATA VALIDATION")
    logger.info("=" * 60)

    validation = DataValidation(
        config.get_data_validation_config(),
        ingestion_artifact
    )

    validation_artifact = (
        validation.initiate_data_validation()
    )

    if not validation_artifact.validation_status:

        raise RuntimeError(
            "Dataset validation failed"
        )

    # Data transformation
    logger.info("=" * 60)
    logger.info("STAGE 3: DATA TRANSFORMATION")
    logger.info("=" * 60)

    transformation = DataTransformation(
        config.get_data_transformation_config(),
        ingestion_artifact,
        validation_artifact
    )

    transformation_artifact = (
        transformation.initiate_data_transformation()
    )

    return transformation_artifact


# =========================================
# Verify Evaluation Results
# =========================================

def verify_results(
    artifact,
    expected_samples,
    selection
):

    if artifact.total_samples != expected_samples:

        raise ValueError(
            "Incorrect evaluation sample count"
        )

    if artifact.model_name != selection["model_name"]:

        raise ValueError(
            "Evaluated model mismatch"
        )

    if artifact.stage != selection["stage"]:

        raise ValueError(
            "Evaluated stage mismatch"
        )

    if artifact.checkpoint_epoch != (
        selection["checkpoint_epoch"]
    ):

        raise ValueError(
            "Evaluated checkpoint epoch mismatch"
        )

    metrics = artifact.metrics

    if not np.isclose(
        metrics["threshold"],
        selection["selected_threshold"],
        rtol=0,
        atol=1e-12
    ):

        raise ValueError(
            "Classification threshold mismatch"
        )

    total = (
        metrics["TP"]
        + metrics["TN"]
        + metrics["FP"]
        + metrics["FN"]
    )

    if total != expected_samples:

        raise ValueError(
            "Confusion matrix count mismatch"
        )

    calculated_accuracy = (
        (metrics["TP"] + metrics["TN"])
        / expected_samples
    )

    if not np.isclose(
        calculated_accuracy,
        metrics["accuracy"]
    ):

        raise ValueError(
            "Accuracy verification failed"
        )

    if not artifact.metrics_path.is_file():

        raise FileNotFoundError(
            "Evaluation metrics missing"
        )

    if not artifact.predictions_path.is_file():

        raise FileNotFoundError(
            "Evaluation predictions missing"
        )

    predictions = pd.read_csv(
        artifact.predictions_path
    )

    if len(predictions) != expected_samples:

        raise ValueError(
            "Prediction count mismatch"
        )

    if not predictions[
        "sample_index"
    ].is_unique:

        raise ValueError(
            "Duplicate prediction indices"
        )

    if not predictions[
        "probability"
    ].between(0, 1).all():

        raise ValueError(
            "Invalid prediction probabilities"
        )

    if not predictions[
        "true_label"
    ].isin([0, 1]).all():

        raise ValueError(
            "Invalid ground-truth labels"
        )

    expected_predictions = (
        predictions["probability"]
        >= selection["selected_threshold"]
    ).astype(int)

    if not (
        predictions["predicted_label"]
        == expected_predictions
    ).all():

        raise ValueError(
            "Prediction threshold verification failed"
        )

    with open(
        artifact.metrics_path,
        "r",
        encoding="utf-8"
    ) as file:

        saved_metrics = json.load(file)

    for name in [
        "accuracy",
        "precision",
        "recall",
        "specificity",
        "f1",
        "balanced_accuracy",
        "auc",
        "average_precision"
    ]:

        value = float(saved_metrics[name])

        if not 0 <= value <= 1:

            raise ValueError(
                f"Invalid metric: {name}"
            )

        if not np.isclose(
            value,
            metrics[name],
            rtol=0,
            atol=1e-8
        ):

            raise ValueError(
                f"Saved metric mismatch: {name}"
            )

    print(
        f"{artifact.split} evaluation verified successfully"
    )


# =========================================
# Display Individual Results
# =========================================

def display_results(
    artifact,
    title
):

    metrics = artifact.metrics

    print("\n" + "=" * 75)

    print(title)

    print("=" * 75)

    print(f"Model: {artifact.model_name}")

    print(f"Stage: {artifact.stage}")

    print(f"Split: {artifact.split}")

    print(
        f"Checkpoint epoch: "
        f"{artifact.checkpoint_epoch}"
    )

    print(
        f"Total samples: "
        f"{artifact.total_samples}"
    )

    print(
        f"Threshold: "
        f"{metrics['threshold']:.6f}"
    )

    print("\nClassification Metrics")

    print("-" * 75)

    metric_names = [
        "accuracy",
        "precision",
        "recall",
        "specificity",
        "f1",
        "balanced_accuracy",
        "auc",
        "average_precision"
    ]

    for name in metric_names:

        print(
            f"{name:<25}: "
            f"{metrics[name]:.6f}"
        )

    print("\nConfusion Matrix")

    print("-" * 75)

    for name in ["TP", "TN", "FP", "FN"]:

        print(
            f"{name:<25}: "
            f"{metrics[name]}"
        )

    print(
        f"{'Total errors':<25}: "
        f"{metrics['FP'] + metrics['FN']}"
    )

    print("\nComputational Performance")

    print("-" * 75)

    print(
        f"Inference time: "
        f"{artifact.inference_time_seconds:.4f} seconds"
    )

    print(
        f"Average time per image: "
        f"{metrics['average_time_per_image_ms']:.4f} ms"
    )

    print(
        f"Images per second: "
        f"{metrics['images_per_second']:.2f}"
    )

    print("\nSaved Artifacts")

    print("-" * 75)

    print(artifact.metrics_path)

    print(artifact.predictions_path)


# =========================================
# Validation vs Test Comparison
# =========================================

def create_comparison(
    selection,
    official_artifact,
    unique_artifact,
    output_dir
):

    validation_metrics = dict(
        selection["validation_metrics"]
    )

    validation_metrics["auc"] = (
        selection["validation_auc"]
    )

    validation_metrics["average_precision"] = (
        selection["validation_average_precision"]
    )

    official_metrics = official_artifact.metrics

    unique_metrics = unique_artifact.metrics

    metric_names = [
        "accuracy",
        "precision",
        "recall",
        "specificity",
        "f1",
        "balanced_accuracy",
        "auc",
        "average_precision"
    ]

    records = []

    for metric in metric_names:

        validation_value = float(
            validation_metrics[metric]
        )

        official_value = float(
            official_metrics[metric]
        )

        unique_value = float(
            unique_metrics[metric]
        )

        records.append({

            "metric": metric,

            "validation": validation_value,

            "official_test": official_value,

            "unique_test": unique_value,

            "official_gap": (
                validation_value - official_value
            ),

            "unique_gap": (
                validation_value - unique_value
            )
        })

    comparison = pd.DataFrame(records)

    comparison_path = (
        output_dir
        / "validation_test_comparison.csv"
    )

    comparison.to_csv(
        comparison_path,
        index=False
    )

    print("\n" + "=" * 100)

    print("VALIDATION VS HELD-OUT TEST PERFORMANCE")

    print("=" * 100)

    print(
        comparison.round(6).to_string(
            index=False
        )
    )

    print(
        f"\nComparison saved: {comparison_path}"
    )

    return comparison


# =========================================
# Save Final Evaluation Summary
# =========================================

def save_summary(
    selection,
    official_artifact,
    unique_artifact,
    output_dir
):

    with open(
        official_artifact.metrics_path,
        "r",
        encoding="utf-8"
    ) as file:

        official_metrics = json.load(file)

    with open(
        unique_artifact.metrics_path,
        "r",
        encoding="utf-8"
    ) as file:

        unique_metrics = json.load(file)

    summary = {

        "model_name": selection["model_name"],

        "stage": selection["stage"],

        "checkpoint_epoch": selection[
            "checkpoint_epoch"
        ],

        "checkpoint_sha256": selection[
            "checkpoint_sha256"
        ],

        "selected_threshold": selection[
            "selected_threshold"
        ],

        "selection_split": selection[
            "selection_split"
        ],

        "validation_metrics": {
            **selection["validation_metrics"],
            "auc": selection["validation_auc"],
            "average_precision": selection[
                "validation_average_precision"
            ]
        },

        "official_test_metrics": official_metrics,

        "unique_test_metrics": unique_metrics
    }

    summary_path = (
        output_dir
        / "final_evaluation_summary.json"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            allow_nan=False
        )

    return summary_path


# =========================================
# Main Execution
# =========================================

def main():

    args = parse_arguments()

    start_time = time.perf_counter()

    config = ConfigurationManager()

    logger = config.logger

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    logger.info(
        "Starting PulmoVision final evaluation"
    )

    logger.info(
        f"Device: {device}"
    )

    if device.type == "cuda":

        logger.info(
            f"GPU: {torch.cuda.get_device_name(0)}"
        )

    evaluator = FinalEvaluation(
        config=config,
        device=device
    )

    # Verify selection against Git commit
    verify_selection_checksum(
        config,
        evaluator.selection_path
    )

    # Verify checkpoint and dataset configuration
    selection = evaluator.verify_integrity()

    # Prepare and validate actual data
    loaders = prepare_data(config)

    if len(loaders.test_loader.dataset) != (
        selection["official_test_size"]
    ):

        raise ValueError(
            "Official test dataset size mismatch"
        )

    if len(loaders.unique_test_loader.dataset) != (
        selection["unique_test_size"]
    ):

        raise ValueError(
            "Unique test dataset size mismatch"
        )

    if args.verify_only:

        print("\n" + "=" * 75)

        print("FINAL EVALUATION PRE-FLIGHT CHECKS PASSED")

        print("=" * 75)

        print(
            f"Model: {selection['model_name']}"
        )

        print(
            f"Stage: {selection['stage']}"
        )

        print(
            f"Threshold: "
            f"{selection['selected_threshold']}"
        )

        print(
            f"Official test samples: "
            f"{len(loaders.test_loader.dataset)}"
        )

        print(
            f"Unique test samples: "
            f"{len(loaders.unique_test_loader.dataset)}"
        )

        print("No test inference performed.")

        return

    # Prevent accidental overwriting
    existing_outputs = [
        evaluator.metrics_dir
        / "official_test_metrics.json",

        evaluator.metrics_dir
        / "unique_test_metrics.json",

        evaluator.predictions_dir
        / "official_test_predictions.csv",

        evaluator.predictions_dir
        / "unique_test_predictions.csv",

        evaluator.output_dir
        / "final_evaluation_summary.json"
    ]

    if any(
        path.exists()
        for path in existing_outputs
    ):

        raise FileExistsError(
            "Existing final evaluation outputs detected. "
            "Inspect the previous results before rerunning."
        )

    # Official test evaluation
    logger.info("=" * 60)

    logger.info(
        "STAGE 4: OFFICIAL TEST EVALUATION"
    )

    logger.info("=" * 60)

    official_artifact = (
        evaluator.evaluate_official_test(
            loaders.test_loader
        )
    )

    verify_results(
        official_artifact,
        selection["official_test_size"],
        selection
    )

    display_results(
        official_artifact,
        "OFFICIAL TEST PERFORMANCE"
    )

    # Unique test evaluation
    logger.info("=" * 60)

    logger.info(
        "STAGE 5: UNIQUE TEST EVALUATION"
    )

    logger.info("=" * 60)

    unique_artifact = (
        evaluator.evaluate_unique_test(
            loaders.unique_test_loader
        )
    )

    verify_results(
        unique_artifact,
        selection["unique_test_size"],
        selection
    )

    display_results(
        unique_artifact,
        "DEDUPLICATED TEST PERFORMANCE"
    )

    # Compare results
    create_comparison(
        selection,
        official_artifact,
        unique_artifact,
        evaluator.output_dir
    )

    # Save summary
    summary_path = save_summary(
        selection,
        official_artifact,
        unique_artifact,
        evaluator.output_dir
    )

    elapsed_time = (
        time.perf_counter() - start_time
    )

    print("\n" + "=" * 75)

    print("FINAL EVALUATION COMPLETED SUCCESSFULLY")

    print("=" * 75)

    print(f"Summary: {summary_path}")

    print(
        f"Execution time: "
        f"{elapsed_time:.2f} seconds"
    )


if __name__ == "__main__":

    main()