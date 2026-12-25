import math

import numpy as np
import pytest
import torch
import torch.nn as nn

from torch.utils.data import Dataset, Subset

from pulmovision.components.loss_factory import (
    LossFactory
)

from pulmovision.components.optimizer_factory import (
    OptimizerFactory
)

from pulmovision.components.scheduler_factory import (
    SchedulerFactory
)

from pulmovision.components.early_stopping import (
    EarlyStopping
)

from pulmovision.components.checkpoint_manager import (
    CheckpointManager
)


# ==========================================
# Dummy dataset
# ==========================================

class DummyDataset(Dataset):

    def __init__(self):

        self.labels = np.array([
            [0], [0], [0], [0],
            [1], [1], [1], [1],
            [1], [1], [1], [1]
        ])

    def __len__(self):

        return len(self.labels)

    def __getitem__(self, index):

        return torch.zeros(3, 224, 224), self.labels[index]


# ==========================================
# Lightweight model for testing
# ==========================================

class DummyModel(nn.Module):

    def __init__(self):

        super().__init__()

        self.backbone = nn.Linear(4, 8)

        self.classifier = nn.Linear(8, 1)

        self.fine_tuning = False

        self.freeze_backbone()

    def freeze_backbone(self):

        for parameter in self.backbone.parameters():

            parameter.requires_grad = False

        self.fine_tuning = False

    def unfreeze_last_block(self):

        for parameter in self.backbone.parameters():

            parameter.requires_grad = True

        self.fine_tuning = True

    def get_parameter_groups(
        self,
        backbone_lr,
        classifier_lr
    ):

        return [

            {
                "params": self.backbone.parameters(),
                "lr": backbone_lr
            },

            {
                "params": self.classifier.parameters(),
                "lr": classifier_lr
            }
        ]

    def forward(self, x):

        return self.classifier(
            self.backbone(x)
        )


# ==========================================
# Fixtures
# ==========================================

@pytest.fixture
def dataset():

    return Subset(
        DummyDataset(),
        list(range(12))
    )


@pytest.fixture
def model():

    return DummyModel()


@pytest.fixture
def optimizer_config():

    return {

        "name": "Adam",

        "learning_rate": 0.001,

        "weight_decay": 0.0,

        "beta1": 0.9,

        "beta2": 0.999,

        "epsilon": 1e-8
    }


@pytest.fixture
def fine_tuning_config():

    return {

        "backbone_lr": 0.00001,

        "classifier_lr": 0.0001
    }


@pytest.fixture
def scheduler_config():

    return {

        "name": "ReduceLROnPlateau",

        "mode": "min",

        "factor": 0.5,

        "patience": 1,

        "threshold": 0.0001,

        "threshold_mode": "rel",

        "cooldown": 0,

        "min_lr": 1e-7,

        "eps": 1e-8
    }


@pytest.fixture
def optimizer(model, optimizer_config):

    return OptimizerFactory.create_optimizer(
        model,
        optimizer_config
    )


@pytest.fixture
def scheduler(optimizer, scheduler_config):

    return SchedulerFactory.create_scheduler(
        optimizer,
        scheduler_config
    )


@pytest.fixture
def early_stopping():

    return EarlyStopping(
        patience=3,
        min_delta=0.0001,
        mode="min"
    )


@pytest.fixture
def checkpoint_manager(tmp_path):

    return CheckpointManager(
        checkpoint_dir=tmp_path,
        model_name="dummy",
        stage="frozen"
    )


# ==========================================
# LOSS FACTORY TESTS
# ==========================================

def test_standard_loss():

    criterion = LossFactory.create_loss(
        "BCEWithLogitsLoss",
        device="cpu"
    )

    assert isinstance(
        criterion,
        nn.BCEWithLogitsLoss
    )

    assert criterion.pos_weight is None


def test_class_counts(dataset):

    counts = LossFactory.calculate_class_counts(
        dataset
    )

    assert counts["negative"] == 4

    assert counts["positive"] == 8


def test_positive_weight(dataset):

    weight = LossFactory.calculate_pos_weight(
        dataset
    )

    assert weight == pytest.approx(0.5)


def test_clean_subset_class_counts():

    subset = Subset(
        DummyDataset(),
        [0, 1, 4, 5, 6]
    )

    counts = LossFactory.calculate_class_counts(
        subset
    )

    assert counts == {
        "negative": 2,
        "positive": 3
    }


def test_weighted_loss(dataset):

    criterion = LossFactory.create_loss(
        "BCEWithLogitsLoss",
        device="cpu",
        dataset=dataset,
        use_pos_weight=True
    )

    assert criterion.pos_weight.item() == pytest.approx(0.5)

    logits = torch.zeros(2, 1)

    labels = torch.tensor([[0.0], [1.0]])

    loss = criterion(logits, labels)

    assert loss.item() == pytest.approx(
        0.75 * math.log(2)
    )


def test_zero_logit_loss():

    criterion = LossFactory.create_loss(
        "BCEWithLogitsLoss",
        device="cpu"
    )

    logits = torch.zeros(2, 1)

    labels = torch.tensor([[0.0], [1.0]])

    loss = criterion(logits, labels)

    assert loss.item() == pytest.approx(
        math.log(2)
    )


def test_invalid_loss():

    with pytest.raises(ValueError):

        LossFactory.create_loss(
            "InvalidLoss",
            device="cpu"
        )


def test_missing_dataset_for_weighted_loss():

    with pytest.raises(ValueError):

        LossFactory.create_loss(
            "BCEWithLogitsLoss",
            device="cpu",
            use_pos_weight=True
        )


def test_single_class_dataset():

    subset = Subset(
        DummyDataset(),
        [0, 1, 2, 3]
    )

    with pytest.raises(ValueError):

        LossFactory.calculate_pos_weight(subset)


# ==========================================
# OPTIMIZER FACTORY TESTS
# ==========================================

def test_adam_optimizer(optimizer):

    assert isinstance(
        optimizer,
        torch.optim.Adam
    )


def test_adamw_optimizer(model, optimizer_config):

    optimizer_config["name"] = "AdamW"

    optimizer_config["weight_decay"] = 0.0001

    optimizer = OptimizerFactory.create_optimizer(
        model,
        optimizer_config
    )

    assert isinstance(
        optimizer,
        torch.optim.AdamW
    )

    assert optimizer.param_groups[0][
        "weight_decay"
    ] == pytest.approx(0.0001)


def test_optimizer_learning_rate(optimizer):

    assert optimizer.param_groups[0][
        "lr"
    ] == pytest.approx(0.001)


def test_differential_learning_rates(
    model,
    optimizer_config,
    fine_tuning_config
):

    model.unfreeze_last_block()

    optimizer = OptimizerFactory.create_optimizer(
        model,
        optimizer_config,
        fine_tuning_config
    )

    assert len(optimizer.param_groups) == 2

    assert optimizer.param_groups[0][
        "lr"
    ] == pytest.approx(1e-5)

    assert optimizer.param_groups[1][
        "lr"
    ] == pytest.approx(1e-4)


def test_invalid_optimizer(model, optimizer_config):

    optimizer_config["name"] = "InvalidOptimizer"

    with pytest.raises(ValueError):

        OptimizerFactory.create_optimizer(
            model,
            optimizer_config
        )


@pytest.mark.parametrize(
    "invalid_lr",
    [0, -0.01, float("nan"), float("inf")]
)
def test_invalid_learning_rate(
    model,
    optimizer_config,
    invalid_lr
):

    optimizer_config["learning_rate"] = invalid_lr

    with pytest.raises(ValueError):

        OptimizerFactory.create_optimizer(
            model,
            optimizer_config
        )


def test_missing_fine_tuning_config(
    model,
    optimizer_config
):

    model.unfreeze_last_block()

    with pytest.raises(ValueError):

        OptimizerFactory.create_optimizer(
            model,
            optimizer_config
        )


def test_optimizer_updates_weights(model, optimizer):

    inputs = torch.ones(4, 4)

    labels = torch.ones(4, 1)

    before = model.classifier.bias.detach().clone()

    frozen_before = (
        model.backbone.weight.detach().clone()
    )

    optimizer.zero_grad()

    outputs = model(inputs)

    loss = nn.BCEWithLogitsLoss()(
        outputs,
        labels
    )

    loss.backward()

    optimizer.step()

    assert not torch.equal(
        before,
        model.classifier.bias.detach()
    )

    assert torch.equal(
        frozen_before,
        model.backbone.weight.detach()
    )


# ==========================================
# SCHEDULER TESTS
# ==========================================

def test_scheduler_creation(scheduler):

    assert isinstance(
        scheduler,
        torch.optim.lr_scheduler.ReduceLROnPlateau
    )


def test_scheduler_reduces_lr(
    scheduler,
    optimizer
):

    for loss in [0.5, 0.6, 0.7]:

        scheduler.step(loss)

    assert optimizer.param_groups[0][
        "lr"
    ] == pytest.approx(0.0005)


def test_scheduler_keeps_lr_on_improvement(
    scheduler,
    optimizer
):

    for loss in [0.5, 0.4, 0.3]:

        scheduler.step(loss)

    assert optimizer.param_groups[0][
        "lr"
    ] == pytest.approx(0.001)


def test_scheduler_minimum_lr(
    optimizer,
    scheduler_config
):

    scheduler_config["min_lr"] = 0.00025

    scheduler = SchedulerFactory.create_scheduler(
        optimizer,
        scheduler_config
    )

    for loss in [0.5] + [0.8] * 20:

        scheduler.step(loss)

    assert optimizer.param_groups[0][
        "lr"
    ] == pytest.approx(0.00025)


def test_invalid_scheduler(
    optimizer,
    scheduler_config
):

    scheduler_config["name"] = "InvalidScheduler"

    with pytest.raises(ValueError):

        SchedulerFactory.create_scheduler(
            optimizer,
            scheduler_config
        )


def test_invalid_scheduler_factor(
    optimizer,
    scheduler_config
):

    scheduler_config["factor"] = 1.5

    with pytest.raises(ValueError):

        SchedulerFactory.create_scheduler(
            optimizer,
            scheduler_config
        )


# ==========================================
# EARLY STOPPING TESTS
# ==========================================

def test_initial_improvement(early_stopping):

    assert early_stopping.step(0.5, 1) is True


def test_early_stopping_trigger(early_stopping):

    losses = [0.5, 0.4, 0.5, 0.6, 0.7]

    for epoch, loss in enumerate(losses, start=1):

        early_stopping.step(loss, epoch)

    assert early_stopping.early_stop is True

    assert early_stopping.best_epoch == 2


def test_early_stopping_counter_reset(early_stopping):

    early_stopping.step(0.5, 1)

    early_stopping.step(0.6, 2)

    assert early_stopping.counter == 1

    early_stopping.step(0.4, 3)

    assert early_stopping.counter == 0


def test_minimum_delta(early_stopping):

    early_stopping.step(0.5, 1)

    improved = early_stopping.step(
        0.49999,
        2
    )

    assert improved is False


def test_early_stopping_max_mode():

    stopper = EarlyStopping(
        patience=2,
        mode="max"
    )

    assert stopper.step(0.7, 1) is True

    assert stopper.step(0.8, 2) is True

    assert stopper.step(0.75, 3) is False


@pytest.mark.parametrize(
    "invalid_score",
    [float("nan"), float("inf"), -float("inf")]
)
def test_invalid_validation_score(
    early_stopping,
    invalid_score
):

    with pytest.raises(ValueError):

        early_stopping.step(
            invalid_score,
            1
        )


def test_early_stopping_state_restore(
    early_stopping
):

    early_stopping.step(0.5, 1)

    early_stopping.step(0.6, 2)

    restored = EarlyStopping()

    restored.load_state_dict(
        early_stopping.state_dict()
    )

    assert restored.counter == 1

    assert restored.best_epoch == 1


# ==========================================
# CHECKPOINT MANAGER TESTS
# ==========================================

def test_checkpoint_creation(
    checkpoint_manager,
    model,
    optimizer,
    scheduler,
    early_stopping
):

    checkpoint_manager.save(
        model,
        optimizer,
        scheduler,
        early_stopping,
        epoch=1,
        metrics={"val_loss": 0.5},
        is_best=True
    )

    assert checkpoint_manager.best_path.exists()

    assert checkpoint_manager.last_path.exists()


def test_checkpoint_weight_restore(
    checkpoint_manager,
    model,
    optimizer,
    scheduler,
    early_stopping
):

    original = model.classifier.weight.detach().clone()

    checkpoint_manager.save(
        model,
        optimizer,
        scheduler,
        early_stopping,
        epoch=1,
        metrics={"val_loss": 0.5},
        is_best=True
    )

    with torch.no_grad():

        model.classifier.weight.zero_()

    checkpoint_manager.load(model)

    assert torch.equal(
        original,
        model.classifier.weight.detach()
    )


def test_missing_checkpoint(
    checkpoint_manager,
    model
):

    with pytest.raises(FileNotFoundError):

        checkpoint_manager.load(model)


def test_invalid_checkpoint_type(
    checkpoint_manager,
    model
):

    with pytest.raises(ValueError):

        checkpoint_manager.load(
            model,
            checkpoint_type="invalid"
        )


def test_checkpoint_optimizer_restore(
    checkpoint_manager,
    model,
    optimizer,
    scheduler,
    early_stopping,
    optimizer_config,
    scheduler_config
):

    x = torch.ones(4, 4)

    y = torch.ones(4, 1)

    optimizer.zero_grad()

    loss = nn.BCEWithLogitsLoss()(model(x), y)

    loss.backward()

    optimizer.step()

    scheduler.step(0.5)

    early_stopping.step(0.5, 1)

    original_state = optimizer.state[
        model.classifier.weight
    ]

    original_momentum = original_state[
        "exp_avg"
    ].clone()

    checkpoint_manager.save(
        model,
        optimizer,
        scheduler,
        early_stopping,
        epoch=1,
        metrics={"val_loss": 0.5},
        is_best=True
    )

    new_optimizer = OptimizerFactory.create_optimizer(
        model,
        optimizer_config
    )

    new_scheduler = SchedulerFactory.create_scheduler(
        new_optimizer,
        scheduler_config
    )

    new_stopper = EarlyStopping()

    checkpoint_manager.load(
        model,
        optimizer=new_optimizer,
        scheduler=new_scheduler,
        early_stopping=new_stopper,
        checkpoint_type="last"
    )

    restored_momentum = new_optimizer.state[
        model.classifier.weight
    ]["exp_avg"]

    assert torch.equal(
        original_momentum,
        restored_momentum
    )

    assert new_stopper.best_epoch == 1

    assert new_scheduler.best == pytest.approx(0.5)