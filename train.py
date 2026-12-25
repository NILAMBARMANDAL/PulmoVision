import argparse

from pulmovision.pipeline.training_pipeline import (
    TrainingPipeline
)


def parse_arguments():

    parser = argparse.ArgumentParser(

        description=(
            "PulmoVision model training pipeline"
        )
    )

    parser.add_argument(

        "--model",

        type=str,

        choices=[
            "resnet18",
            "densenet121"
        ],

        required=True,

        help="Model architecture"
    )

    parser.add_argument(

        "--stage",

        type=str,

        choices=[
            "frozen",
            "fine_tuned"
        ],

        default="frozen",

        help="Training stage"
    )

    parser.add_argument(

        "--resume",

        action="store_true",

        help="Resume from the latest checkpoint"
    )

    parser.add_argument(

        "--smoke-test",

        action="store_true",

        help="Run a small experiment on real data"
    )

    return parser.parse_args()


def main():

    args = parse_arguments()

    pipeline = TrainingPipeline(

        model_name=args.model,

        stage=args.stage,

        resume=args.resume,

        smoke_test=args.smoke_test
    )

    artifact = pipeline.run()

    print("\n" + "=" * 60)

    print("PULMOVISION TRAINING SUMMARY")

    print("=" * 60)

    print("Model:", artifact.model_name)

    print("Stage:", artifact.stage)

    print("Best epoch:", artifact.best_epoch)

    print(
        "Best validation loss:",
        artifact.best_val_loss
    )

    print(
        "Total epochs:",
        artifact.total_epochs
    )

    print(
        "Early stopped:",
        artifact.early_stopped
    )

    print(
        "Best model:",
        artifact.best_model_path
    )

    print(
        "Last model:",
        artifact.last_model_path
    )

    print(
        "History:",
        artifact.history_path
    )


if __name__ == "__main__":

    main()