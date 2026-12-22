import torch
import torch.nn as nn
import numpy as np

from torch.utils.data import Subset


class LossFactory:

    @staticmethod
    def calculate_class_counts(dataset):

        if not isinstance(dataset, Subset):

            raise TypeError(
                "Expected a PyTorch Subset"
            )

        labels = np.asarray(
            dataset.dataset.labels
        )

        indices = np.asarray(
            dataset.indices,
            dtype=np.int64
        )

        selected_labels = labels[indices].reshape(-1)

        if not np.isin(
            selected_labels, [0, 1]
        ).all():

            raise ValueError(
                "Dataset contains invalid labels"
            )

        negative_count = int(
            np.sum(selected_labels == 0)
        )

        positive_count = int(
            np.sum(selected_labels == 1)
        )

        if negative_count == 0 or positive_count == 0:

            raise ValueError(
                "Both classes must be present"
            )

        return {

            "negative": negative_count,

            "positive": positive_count
        }

    @staticmethod
    def calculate_pos_weight(dataset):

        counts = LossFactory.calculate_class_counts(
            dataset
        )

        return (

            counts["negative"]

            / counts["positive"]
        )

    @classmethod
    def create_loss(

        cls,

        loss_name,

        device,

        dataset=None,

        use_pos_weight=False
    ):

        if loss_name != "BCEWithLogitsLoss":

            raise ValueError(
                f"Unsupported loss function: {loss_name}"
            )

        if not isinstance(use_pos_weight, bool):

            raise TypeError(
                "use_pos_weight must be a boolean"
            )

        if use_pos_weight:

            if dataset is None:

                raise ValueError(
                    "Training dataset is required "
                    "for weighted loss"
                )

            weight = cls.calculate_pos_weight(
                dataset
            )

            pos_weight = torch.tensor(

                [weight],

                dtype=torch.float32,

                device=device
            )

            return nn.BCEWithLogitsLoss(

                pos_weight=pos_weight
            )

        return nn.BCEWithLogitsLoss()