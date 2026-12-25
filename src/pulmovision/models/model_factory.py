import torch.nn as nn

from pulmovision.models.resnet18 import (
    PulmoVisionResNet18
)

from pulmovision.models.densenet121 import (
    PulmoVisionDenseNet121
)


class ModelFactory:

    _MODELS = {

        "resnet18": PulmoVisionResNet18,

        "densenet121": PulmoVisionDenseNet121
    }

    @classmethod
    def get_available_models(cls):

        return list(cls._MODELS.keys())

    @classmethod
    def create_model(
        cls,
        model_name: str,
        pretrained: bool = True,
        fine_tune: bool = False
    ) -> nn.Module:

        if not isinstance(model_name, str):

            raise TypeError(
                "Model name must be a string"
            )

        model_name = model_name.strip().lower()

        if model_name not in cls._MODELS:

            raise ValueError(

                f"Unsupported model: {model_name}. "

                f"Available models: "
                f"{cls.get_available_models()}"
            )

        model_class = cls._MODELS[model_name]

        model = model_class(
            pretrained=pretrained
        )

        if fine_tune:

            model.unfreeze_last_block()

        return model