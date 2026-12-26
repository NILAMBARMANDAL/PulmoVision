import argparse

from pulmovision.pipeline.evaluation_pipeline import (
    EvaluationPipeline
)


def parse_arguments():

    parser = argparse.ArgumentParser(
        description=(
            "PulmoVision automated validation "
            "and model comparison"
        )
    )

    parser.add_argument(

        "--no-plots",

        action="store_true",

        help="Skip visualization generation"
    )

    return parser.parse_args()


def main():

    args = parse_arguments()

    pipeline = EvaluationPipeline(
        generate_plots=not args.no_plots
    )

    results = pipeline.run()

    comparison = results["comparison"]

    ranking = results["ranking"]

    best_model = results["best_model"]

    plots = results["plots"]

    elapsed_time = results["elapsed_time"]

    # =========================================
    # Performance Comparison
    # =========================================

    print("\n" + "=" * 100)
    print("PULMOVISION EVALUATION SUMMARY")
    print("=" * 100)

    performance_columns = [
        "model_name",
        "stage",
        "best_epoch",
        "accuracy",
        "precision",
        "recall",
        "specificity",
        "f1",
        "balanced_accuracy",
        "auc"
    ]

    print("\nModel Performance")
    print("-" * 100)

    print(
        comparison[
            performance_columns
        ].round(5).to_string(index=False)
    )

    # =========================================
    # Classification Errors
    # =========================================

    print("\nClassification Errors")
    print("-" * 100)

    error_columns = [
        "model_name",
        "stage",
        "TP",
        "TN",
        "FP",
        "FN",
        "total_errors"
    ]

    print(
        comparison[
            error_columns
        ].to_string(index=False)
    )

    # =========================================
    # Model Ranking
    # =========================================

    print("\nModel Ranking")
    print("-" * 100)

    ranking_columns = [
        "rank",
        "model_name",
        "stage",
        "balanced_accuracy",
        "recall",
        "auc"
    ]

    print(
        ranking[
            ranking_columns
        ].round(6).to_string(index=False)
    )

    # =========================================
    # Best Validation Model
    # =========================================

    print("\n" + "=" * 65)
    print("BEST VALIDATION MODEL")
    print("=" * 65)

    print(
        f"Model: {best_model['model_name']}"
    )

    print(
        f"Stage: {best_model['stage']}"
    )

    print(
        f"Checkpoint epoch: "
        f"{best_model['best_epoch']}"
    )

    print(
        f"Accuracy: "
        f"{best_model['accuracy']:.6f}"
    )

    print(
        f"Precision: "
        f"{best_model['precision']:.6f}"
    )

    print(
        f"Recall: "
        f"{best_model['recall']:.6f}"
    )

    print(
        f"Specificity: "
        f"{best_model['specificity']:.6f}"
    )

    print(
        f"F1 Score: "
        f"{best_model['f1']:.6f}"
    )

    print(
        f"Balanced Accuracy: "
        f"{best_model['balanced_accuracy']:.6f}"
    )

    print(
        f"ROC-AUC: "
        f"{best_model['auc']:.6f}"
    )

    print(
        f"False Positives: "
        f"{best_model['FP']}"
    )

    print(
        f"False Negatives: "
        f"{best_model['FN']}"
    )

    # =========================================
    # Generated Artifacts
    # =========================================

    print("\nGenerated Visualizations")
    print("-" * 65)

    if plots:

        for name, path in plots.items():

            print(
                f"{name}: {path}"
            )

    else:

        print(
            "Visualization generation skipped"
        )

    print("\n" + "=" * 65)

    print(
        f"Models evaluated: {len(comparison)}"
    )

    print(
        f"Plots generated: {len(plots)}"
    )

    print(
        f"Execution time: {elapsed_time:.2f} seconds"
    )

    print(
        "Evaluation completed successfully."
    )

    print("=" * 65)


if __name__ == "__main__":

    main()