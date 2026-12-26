import argparse

from pulmovision.pipeline.threshold_pipeline import (
    ThresholdOptimizationPipeline
)


def parse_arguments():

    parser = argparse.ArgumentParser(
        description=(
            "PulmoVision classification threshold "
            "optimization pipeline"
        )
    )

    parser.add_argument(
        "--model",
        type=str,
        default="resnet18",
        choices=[
            "resnet18",
            "densenet121"
        ],
        help="Model architecture"
    )

    parser.add_argument(
        "--stage",
        type=str,
        default="fine_tuned",
        choices=[
            "frozen",
            "fine_tuned"
        ],
        help="Training stage"
    )

    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip threshold visualization"
    )

    return parser.parse_args()


def main():

    args = parse_arguments()

    pipeline = ThresholdOptimizationPipeline(

        model_name=args.model,

        stage=args.stage,

        generate_plots=not args.no_plots
    )

    results = pipeline.run()

    artifact = results["artifact"]

    comparison = results["comparison"]

    plots = results["plots"]

    elapsed_time = results["elapsed_time"]

    # =========================================
    # Optimization Summary
    # =========================================

    print("\n" + "=" * 110)

    print("PULMOVISION THRESHOLD OPTIMIZATION SUMMARY")

    print("=" * 110)

    print(f"Model: {artifact.model_name}")

    print(f"Stage: {artifact.stage}")

    print(
        f"Optimization split: Validation"
    )

    print(
        f"Total validation samples: "
        f"{artifact.default_metrics['total_samples']}"
    )

    # =========================================
    # Strategy Comparison
    # =========================================

    columns = [
        "strategy",
        "threshold",
        "accuracy",
        "precision",
        "recall",
        "specificity",
        "f1",
        "f2",
        "balanced_accuracy"
    ]

    print("\nStrategy Comparison")

    print("-" * 110)

    print(
        comparison[columns]
        .round(6)
        .to_string(index=False)
    )

    # =========================================
    # Classification Errors
    # =========================================

    print("\nClassification Errors")

    print("-" * 110)

    print(
        comparison[
            [
                "strategy",
                "threshold",
                "TP",
                "TN",
                "FP",
                "FN",
                "total_errors"
            ]
        ].round(6).to_string(index=False)
    )

    # =========================================
    # Selected Threshold
    # =========================================

    print("\n" + "=" * 70)

    print("SELECTED THRESHOLD")

    print("=" * 70)

    print(
        f"Optimization strategy: "
        f"{artifact.selected_strategy}"
    )

    print(
        f"Selected threshold: "
        f"{artifact.selected_threshold:.10f}"
    )

    print(
        f"Minimum required recall: "
        f"{pipeline.threshold_config.minimum_recall:.2%}"
    )

    # =========================================
    # Baseline Comparison
    # =========================================

    print("\nDefault vs Optimized Performance")

    print("-" * 80)

    print(
        f"{'Metric':<25}"
        f"{'Default':>15}"
        f"{'Optimized':>15}"
        f"{'Change':>15}"
    )

    metrics = [
        "threshold",
        "accuracy",
        "precision",
        "recall",
        "specificity",
        "f1",
        "f2",
        "balanced_accuracy",
        "youden_j",
        "npv",
        "fpr",
        "fnr",
        "FP",
        "FN",
        "total_errors"
    ]

    for metric in metrics:

        before = artifact.default_metrics[
            metric
        ]

        after = artifact.optimized_metrics[
            metric
        ]

        difference = after - before

        if metric in (
            "FP",
            "FN",
            "total_errors"
        ):

            print(
                f"{metric:<25}"
                f"{before:>15d}"
                f"{after:>15d}"
                f"{difference:>+15d}"
            )

        else:

            print(
                f"{metric:<25}"
                f"{before:>15.6f}"
                f"{after:>15.6f}"
                f"{difference:>+15.6f}"
            )

    # =========================================
    # Generated Artifacts
    # =========================================

    print("\nGenerated Artifacts")

    print("-" * 80)

    print(artifact.threshold_table_path)

    print(artifact.strategy_comparison_path)

    print(artifact.selected_threshold_path)

    # =========================================
    # Visualizations
    # =========================================

    print("\nGenerated Visualizations")

    print("-" * 80)

    if plots:

        for name, path in plots.items():

            print(f"{name}: {path}")

    else:

        print(
            "Visualization generation skipped"
        )

    # =========================================
    # Final Summary
    # =========================================

    print("\n" + "=" * 80)

    print(
        f"Strategies evaluated: {len(comparison)}"
    )

    print(
        f"Plots generated: {len(plots)}"
    )

    print(
        f"Execution time: {elapsed_time:.2f} seconds"
    )

    print(
        "Threshold optimization completed successfully."
    )

    print("=" * 80)


if __name__ == "__main__":

    main()