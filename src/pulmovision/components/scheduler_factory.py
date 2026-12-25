import math

from torch.optim import Optimizer

from torch.optim.lr_scheduler import (
    ReduceLROnPlateau
)


class SchedulerFactory:

    @staticmethod
    def create_scheduler(
        optimizer,
        scheduler_config
    ):

        if not isinstance(optimizer, Optimizer):

            raise TypeError(
                "Expected a PyTorch optimizer"
            )

        scheduler_name = (
            scheduler_config["name"]
            .strip()
            .lower()
        )

        if scheduler_name != "reducelronplateau":

            raise ValueError(
                f"Unsupported scheduler: {scheduler_name}"
            )

        mode = scheduler_config.get(
            "mode", "min"
        )

        factor = float(
            scheduler_config.get("factor", 0.5)
        )

        patience = scheduler_config.get(
            "patience", 1
        )

        threshold = float(
            scheduler_config.get("threshold", 1e-4)
        )

        threshold_mode = scheduler_config.get(
            "threshold_mode", "rel"
        )

        cooldown = scheduler_config.get(
            "cooldown", 0
        )

        min_lr = float(
            scheduler_config.get("min_lr", 1e-7)
        )

        eps = float(
            scheduler_config.get("eps", 1e-8)
        )

        if mode not in ("min", "max"):

            raise ValueError(
                "Mode must be min or max"
            )

        if not 0 < factor < 1:

            raise ValueError(
                "Factor must be between 0 and 1"
            )

        if type(patience) is not int or patience < 0:

            raise ValueError(
                "Patience must be a non-negative integer"
            )

        if threshold_mode not in ("rel", "abs"):

            raise ValueError(
                "Threshold mode must be rel or abs"
            )

        if type(cooldown) is not int or cooldown < 0:

            raise ValueError(
                "Cooldown must be a non-negative integer"
            )

        for name, value in {

            "threshold": threshold,

            "min_lr": min_lr,

            "eps": eps

        }.items():

            if not math.isfinite(value) or value < 0:

                raise ValueError(
                    f"{name} must be non-negative and finite"
                )

        scheduler = ReduceLROnPlateau(

            optimizer=optimizer,

            mode=mode,

            factor=factor,

            patience=patience,

            threshold=threshold,

            threshold_mode=threshold_mode,

            cooldown=cooldown,

            min_lr=min_lr,

            eps=eps
        )

        return scheduler