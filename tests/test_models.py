import pytest
import torch
import torch.nn as nn

from pulmovision.models.model_factory import (
    ModelFactory
)

from pulmovision.models.resnet18 import (
    PulmoVisionResNet18
)

from pulmovision.models.densenet121 import (
    PulmoVisionDenseNet121
)


MODEL_NAMES = [
    "resnet18",
    "densenet121"
]


@pytest.fixture(params=MODEL_NAMES)
def model(request):

    return ModelFactory.create_model(
        model_name=request.param,
        pretrained=False
    )


@pytest.fixture
def dummy_input():

    generator = torch.Generator().manual_seed(42)

    return torch.randn(
        2, 3, 224, 224,
        generator=generator
    )


# Test 1
def test_available_models():

    available = ModelFactory.get_available_models()

    assert "resnet18" in available

    assert "densenet121" in available


# Test 2
@pytest.mark.parametrize(
    "name, expected_class",
    [
        ("resnet18", PulmoVisionResNet18),
        ("densenet121", PulmoVisionDenseNet121)
    ]
)
def test_model_creation(name, expected_class):

    model = ModelFactory.create_model(
        name,
        pretrained=False
    )

    assert isinstance(model, expected_class)


# Test 3
def test_invalid_model():

    with pytest.raises(
        ValueError,
        match="Unsupported model"
    ):

        ModelFactory.create_model(
            "vgg16",
            pretrained=False
        )


# Test 4
def test_invalid_model_type():

    with pytest.raises(TypeError):

        ModelFactory.create_model(
            123,
            pretrained=False
        )


# Test 5
def test_model_name_sanitization():

    model = ModelFactory.create_model(
        "  RESNET18  ",
        pretrained=False
    )

    assert isinstance(
        model,
        PulmoVisionResNet18
    )


# Test 6
def test_forward_shape(model, dummy_input):

    model.eval()

    with torch.no_grad():

        output = model(dummy_input)

    assert output.shape == (2, 1)

    assert output.dtype == torch.float32

    assert torch.isfinite(output).all()


# Test 7
def test_frozen_parameter_counts(model):

    counts = model.get_parameter_counts()

    if isinstance(model, PulmoVisionResNet18):

        assert counts["total"] == 11177025

        assert counts["trainable"] == 513

    else:

        assert counts["total"] == 6954881

        assert counts["trainable"] == 1025

    assert (
        counts["trainable"] + counts["frozen"]
        == counts["total"]
    )


# Test 8
def test_fine_tuning_parameter_counts(model):

    model.unfreeze_last_block()

    counts = model.get_parameter_counts()

    if isinstance(model, PulmoVisionResNet18):

        assert counts["trainable"] == 8394241

    else:

        assert counts["trainable"] == 2161153


# Test 9
def test_refreeze_backbone(model):

    initial = model.get_parameter_counts()

    model.unfreeze_last_block()

    model.freeze_backbone()

    final = model.get_parameter_counts()

    assert initial == final

    assert model.fine_tuning is False


# Test 10
def test_frozen_batchnorm(model):

    model.train()

    for module in model.modules():

        if isinstance(module, nn.BatchNorm2d):

            assert module.training is False


# Test 11
def test_fine_tuning_batchnorm(model):

    model.unfreeze_last_block()

    model.train()

    if isinstance(model, PulmoVisionResNet18):

        assert model.model.bn1.training is False

        assert (
            model.model.layer4[0].bn1.training
            is True
        )

    else:

        assert (
            model.model.features.norm0.training
            is False
        )

        assert (
            model.model.features.norm5.training
            is True
        )


# Test 12
def test_evaluation_mode(model):

    model.unfreeze_last_block()

    model.eval()

    for module in model.modules():

        if isinstance(module, nn.BatchNorm2d):

            assert module.training is False


# Test 13
def test_frozen_parameter_groups(model):

    groups = model.get_parameter_groups(

        backbone_lr=0.00001,

        classifier_lr=0.0001
    )

    assert len(groups) == 1

    assert groups[0]["lr"] == 0.0001


# Test 14
def test_fine_tuning_parameter_groups(model):

    model.unfreeze_last_block()

    groups = model.get_parameter_groups(

        backbone_lr=0.00001,

        classifier_lr=0.0001
    )

    assert len(groups) == 2

    assert groups[0]["lr"] == 0.00001

    assert groups[1]["lr"] == 0.0001


# Test 15
def test_parameter_group_coverage(model):

    model.unfreeze_last_block()

    groups = model.get_parameter_groups(

        backbone_lr=0.00001,

        classifier_lr=0.0001
    )

    optimizer_parameters = [

        id(parameter)

        for group in groups

        for parameter in group["params"]
    ]

    trainable_parameters = {

        id(parameter)

        for parameter in model.parameters()

        if parameter.requires_grad
    }

    assert set(optimizer_parameters) == (
        trainable_parameters
    )

    assert len(optimizer_parameters) == len(
        set(optimizer_parameters)
    )


# Test 16
def test_frozen_gradient_flow(model, dummy_input):

    model.train()

    labels = torch.tensor(
        [[0.0], [1.0]]
    )

    criterion = nn.BCEWithLogitsLoss()

    outputs = model(dummy_input)

    loss = criterion(outputs, labels)

    loss.backward()

    for parameter in model.parameters():

        if parameter.requires_grad:

            assert parameter.grad is not None

            assert torch.isfinite(
                parameter.grad
            ).all()

        else:

            assert parameter.grad is None


# Test 17
def test_fine_tuning_gradient_flow(
    model,
    dummy_input
):

    model.unfreeze_last_block()

    model.train()

    labels = torch.tensor(
        [[0.0], [1.0]]
    )

    criterion = nn.BCEWithLogitsLoss()

    outputs = model(dummy_input)

    loss = criterion(outputs, labels)

    loss.backward()

    for parameter in model.parameters():

        if parameter.requires_grad:

            assert parameter.grad is not None

            assert torch.isfinite(
                parameter.grad
            ).all()

        else:

            assert parameter.grad is None


# Test 18
def test_factory_fine_tune_option():

    model = ModelFactory.create_model(

        "resnet18",

        pretrained=False,

        fine_tune=True
    )

    assert model.fine_tuning is True

    assert (
        model.get_parameter_counts()["trainable"]
        == 8394241
    )