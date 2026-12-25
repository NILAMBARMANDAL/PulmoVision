import torch.nn as nn

from torchvision.models import (
    densenet121,
    DenseNet121_Weights
)


class PulmoVisionDenseNet121(nn.Module):

    def __init__(self, pretrained=True):

        super().__init__()

        weights = (
            DenseNet121_Weights.DEFAULT
            if pretrained
            else None
        )

        self.model = densenet121(
            weights=weights
        )

        self.num_features = (
            self.model.classifier.in_features
        )

        self.model.classifier = nn.Linear(
            self.num_features,
            1
        )

        self.fine_tuning = False

        self.freeze_backbone()

    def freeze_backbone(self):

        for parameter in self.model.parameters():

            parameter.requires_grad = False

        for parameter in self.model.classifier.parameters():

            parameter.requires_grad = True

        self.fine_tuning = False

        self.train(self.training)

    def unfreeze_last_block(self):

        for parameter in (
            self.model.features.denseblock4.parameters()
        ):

            parameter.requires_grad = True

        for parameter in (
            self.model.features.norm5.parameters()
        ):

            parameter.requires_grad = True

        for parameter in (
            self.model.classifier.parameters()
        ):

            parameter.requires_grad = True

        self.fine_tuning = True

        self.train(self.training)

    def train(self, mode=True):

        super().train(mode)

        if mode:

            for module in self.model.modules():

                if isinstance(module, nn.BatchNorm2d):

                    if not any(
                        parameter.requires_grad
                        for parameter in module.parameters()
                    ):

                        module.eval()

        return self

    def get_parameter_counts(self):

        total = sum(
            parameter.numel()
            for parameter in self.parameters()
        )

        trainable = sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )

        frozen = total - trainable

        return {

            "total": total,

            "trainable": trainable,

            "frozen": frozen,

            "trainable_percentage": (
                trainable / total
            ) * 100
        }

    def get_parameter_groups(
        self,
        backbone_lr,
        classifier_lr
    ):

        parameter_groups = []

        if self.fine_tuning:

            backbone_parameters = list(
                self.model.features.denseblock4.parameters()
            )

            backbone_parameters += list(
                self.model.features.norm5.parameters()
            )

            parameter_groups.append({

                "params": backbone_parameters,

                "lr": backbone_lr
            })

        parameter_groups.append({

            "params": self.model.classifier.parameters(),

            "lr": classifier_lr
        })

        return parameter_groups

    def forward(self, x):

        return self.model(x)