from pulmovision.config.configuration import (
    ConfigurationManager
)

from pulmovision.components.generalization_analysis import (
    GeneralizationAnalysis
)


def main():

    config = ConfigurationManager()

    analyzer = GeneralizationAnalysis(config)

    results = analyzer.run()

    print("\n" + "=" * 100)
    print("PULMOVISION GENERALIZATION ANALYSIS")
    print("=" * 100)

    print("Model:", analyzer.model_name)
    print("Stage:", analyzer.stage)
    print("Threshold:", analyzer.threshold)

    sections = {
        "generalization_gap": "GENERALIZATION GAP",
        "class_distribution": "CLASS DISTRIBUTION",
        "probability_distribution": "PROBABILITY DISTRIBUTION",
        "error_analysis": "CLASSIFICATION ERROR ANALYSIS"
    }

    for key, title in sections.items():

        print("\n" + "=" * 100)
        print(title)
        print("=" * 100)

        print(
            results[key].to_string(
                index=False,
                float_format=lambda x: f"{x:.6f}"
            )
        )

    errors = results["misclassified_samples"]

    official_errors = errors[
        errors["split"] == "official_test"
    ]

    print("\n" + "=" * 100)
    print("TOP 10 HIGHEST-SCORING INCORRECT PREDICTIONS")
    print("=" * 100)

    print(
        official_errors[
            [
                "sample_index",
                "true_label",
                "predicted_label",
                "probability",
                "error_type",
                "predicted_class_score"
            ]
        ].head(10).to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\n" + "=" * 100)
    print("OFFICIAL TEST FALSE NEGATIVES")
    print("=" * 100)

    false_negatives = official_errors[
        official_errors["error_type"] == "FN"
    ]

    print(
        false_negatives.to_string(
            index=False
        )
    )

    print("\n" + "=" * 100)
    print("ARTIFACT VERIFICATION")
    print("=" * 100)

    expected_files = [
        "generalization_gap.csv",
        "class_distribution.csv",
        "probability_distribution.csv",
        "error_analysis.csv",
        "misclassified_samples.csv",
        "generalization_report.json"
    ]

    for filename in expected_files:

        path = analyzer.output_dir / filename

        if not path.is_file() or path.stat().st_size == 0:

            raise RuntimeError(
                f"Missing or empty artifact: {path}"
            )

        print(f"{filename:<45} VERIFIED")

    print("\nOutput directory:", analyzer.output_dir)

    print("\nGeneralization analysis completed successfully.")
    print("No additional inference performed.")
    print("Frozen threshold unchanged.")
    print("=" * 100)


if __name__ == "__main__":
    main()