from pulmovision.config.configuration import (
    ConfigurationManager
)

from pulmovision.components.model_selection import (
    ModelSelection
)


def main():

    config = ConfigurationManager()

    selector = ModelSelection(
        config=config
    )

    selection = selector.freeze_selection()

    print("\n" + "=" * 75)

    print("PULMOVISION FINAL MODEL SELECTION")

    print("=" * 75)

    print(
        f"Model: {selection['model_name']}"
    )

    print(
        f"Stage: {selection['stage']}"
    )

    print(
        f"Checkpoint epoch: "
        f"{selection['checkpoint_epoch']}"
    )

    print(
        f"Classification threshold: "
        f"{selection['selected_threshold']}"
    )

    print(
        f"Selection metric: "
        f"{selection['selection_metric']}"
    )

    print(
        f"Threshold strategy: "
        f"{selection['threshold_strategy']}"
    )

    print(
        f"Selection locked: "
        f"{selection['selection_locked']}"
    )

    print("\nValidation Performance")

    print("-" * 75)

    metrics = selection["validation_metrics"]

    metric_names = [
        "accuracy",
        "precision",
        "recall",
        "specificity",
        "f1",
        "f2",
        "balanced_accuracy",
        "youden_j"
    ]

    for name in metric_names:

        print(
            f"{name:<25}: "
            f"{metrics[name]:.6f}"
        )

    print(
        f"{'ROC-AUC':<25}: "
        f"{selection['validation_auc']:.6f}"
    )

    print(
        f"{'Average Precision':<25}: "
        f"{selection['validation_average_precision']:.6f}"
    )

    print("\nClassification Errors")

    print("-" * 75)

    for name in ["TP", "TN", "FP", "FN"]:

        print(
            f"{name:<25}: {metrics[name]}"
        )

    print("\nDataset Information")

    print("-" * 75)

    print(
        f"Dataset: {selection['dataset']}"
    )

    print(
        f"Image size: {selection['image_size']}"
    )

    print(
        f"Validation images: "
        f"{selection['validation_size']}"
    )

    print(
        f"Official test images: "
        f"{selection['official_test_size']}"
    )

    print(
        f"Unique test images: "
        f"{selection['unique_test_size']}"
    )

    print("\nCheckpoint Integrity")

    print("-" * 75)

    print(
        f"Checkpoint size: "
        f"{selection['checkpoint_size_mib']:.2f} MiB"
    )

    print(
        f"Checkpoint SHA-256:\n"
        f"{selection['checkpoint_sha256']}"
    )

    print(
        f"Split file SHA-256:\n"
        f"{selection['split_file_sha256']}"
    )

    print("\nSelection Record")

    print("-" * 75)

    print(selector.selection_path)

    print("\n" + "=" * 75)

    print(
        "Final model selection verified successfully."
    )

    print(
        "No test inference performed by this script."
    )

    print("=" * 75)


if __name__ == "__main__":

    main()