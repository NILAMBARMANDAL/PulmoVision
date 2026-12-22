import torch
import torch.nn as nn

from torchvision.models import (
    resnet18,
    ResNet18_Weights
)


class PulmoVisionResNet18(nn.Module):

    def __init__(self, pretrained=True):

        super().__init__()

        weights = (
            ResNet18_Weights.DEFAULT
            if pretrained
            else None
        )

        self.model = resnet18(
            weights=weights
        )

        self.num_features = self.model.fc.in_features

        self.model.fc = nn.Linear(
            self.num_features,
            1
        )

        self.fine_tuning = False

        self.freeze_backbone()

    def freeze_backbone(self):

        for parameter in self.model.parameters():

            parameter.requires_grad = False

        for parameter in self.model.fc.parameters():

            parameter.requires_grad = True

        self.fine_tuning = False

        self.train(self.training)

    def unfreeze_last_block(self):

        for parameter in self.model.layer4.parameters():

            parameter.requires_grad = True

        for parameter in self.model.fc.parameters():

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

            parameter_groups.append({

                "params": self.model.layer4.parameters(),

                "lr": backbone_lr
            })

        parameter_groups.append({

            "params": self.model.fc.parameters(),

            "lr": classifier_lr
        })

        return parameter_groups

    def forward(self, x):

        return self.model(x)