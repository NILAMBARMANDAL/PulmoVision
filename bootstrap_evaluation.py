from pulmovision.config.configuration import (
    ConfigurationManager
)

from pulmovision.components.bootstrap_evaluation import (
    BootstrapEvaluation
)


def main():

    config = ConfigurationManager()

    evaluator = BootstrapEvaluation(
        config=config,
        n_bootstrap=2000,
        confidence_level=0.95,
        seed=42
    )

    print("\n" + "=" * 85)
    print("PULMOVISION BOOTSTRAP EVALUATION")
    print("=" * 85)

    print("Model:", evaluator.summary["model_name"])
    print("Stage:", evaluator.summary["stage"])
    print("Threshold:", evaluator.threshold)
    print("Bootstrap iterations:", evaluator.n_bootstrap)
    print("Confidence level: 95%")
    print("Random seed:", evaluator.seed)

    results = evaluator.run()

    for split in ("official_test", "unique_test"):

        subset = results[
            results["split"] == split
        ]

        print("\n" + "=" * 85)
        print(split.upper().replace("_", " "))
        print("=" * 85)

        print(
            subset[
                [
                    "metric",
                    "estimate",
                    "ci_lower",
                    "ci_upper",
                    "standard_error"
                ]
            ].to_string(
                index=False,
                float_format=lambda x: f"{x:.6f}"
            )
        )

        print("\n95% Confidence Intervals")
        print("-" * 85)

        for _, row in subset.iterrows():

            print(
                f"{row['metric']:<24}"
                f"{row['estimate'] * 100:>7.2f}% "
                f"[{row['ci_lower'] * 100:.2f}%, "
                f"{row['ci_upper'] * 100:.2f}%]"
            )

    print("\n" + "=" * 85)
    print("GENERATED ARTIFACTS")
    print("=" * 85)

    for path in sorted(evaluator.output_dir.iterdir()):

        if path.is_file():
            print(path.name)

    print("\nOutput directory:", evaluator.output_dir)

    print("\nBootstrap evaluation completed successfully.")
    print("No additional model inference performed.")
    print("=" * 85)


if __name__ == "__main__":
    main()