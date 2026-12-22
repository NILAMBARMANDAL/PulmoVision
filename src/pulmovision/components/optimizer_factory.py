import math

import torch.optim as optim


class OptimizerFactory:

    _OPTIMIZERS = {
        "adam": optim.Adam,
        "adamw": optim.AdamW
    }

    @classmethod
    def get_available_optimizers(cls):

        return list(cls._OPTIMIZERS.keys())

    @classmethod
    def create_optimizer(
        cls,
        model,
        optimizer_config,
        fine_tuning_config=None
    ):

        optimizer_name = (
            optimizer_config["name"]
            .strip()
            .lower()
        )

        if optimizer_name not in cls._OPTIMIZERS:

            raise ValueError(
                f"Unsupported optimizer: {optimizer_name}. "
                f"Available optimizers: "
                f"{cls.get_available_optimizers()}"
            )

        learning_rate = float(
            optimizer_config["learning_rate"]
        )

        weight_decay = float(
            optimizer_config.get("weight_decay", 0.0)
        )

        beta1 = float(
            optimizer_config.get("beta1", 0.9)
        )

        beta2 = float(
            optimizer_config.get("beta2", 0.999)
        )

        epsilon = float(
            optimizer_config.get("epsilon", 1e-8)
        )

        if not math.isfinite(learning_rate) or learning_rate <= 0:

            raise ValueError(
                "Learning rate must be positive and finite"
            )

        if not math.isfinite(weight_decay) or weight_decay < 0:

            raise ValueError(
                "Weight decay must be non-negative and finite"
            )

        if not 0 <= beta1 < 1 or not 0 <= beta2 < 1:

            raise ValueError(
                "Beta values must be between 0 and 1"
            )

        if not math.isfinite(epsilon) or epsilon <= 0:

            raise ValueError(
                "Epsilon must be positive and finite"
            )

        if model.fine_tuning:

            if fine_tuning_config is None:

                raise ValueError(
                    "Fine-tuning configuration is required"
                )

            backbone_lr = float(
                fine_tuning_config["backbone_lr"]
            )

            classifier_lr = float(
                fine_tuning_config["classifier_lr"]
            )

            for lr in (backbone_lr, classifier_lr):

                if not math.isfinite(lr) or lr <= 0:

                    raise ValueError(
                        "Fine-tuning learning rates "
                        "must be positive and finite"
                    )

            parameters = model.get_parameter_groups(
                backbone_lr=backbone_lr,
                classifier_lr=classifier_lr
            )

        else:

            parameters = [
                parameter
                for parameter in model.parameters()
                if parameter.requires_grad
            ]

            if not parameters:

                raise ValueError(
                    "No trainable parameters found"
                )

        optimizer_class = cls._OPTIMIZERS[
            optimizer_name
        ]

        optimizer = optimizer_class(

            parameters,

            lr=learning_rate,

            betas=(beta1, beta2),

            eps=epsilon,

            weight_decay=weight_decay
        )

        return optimizer