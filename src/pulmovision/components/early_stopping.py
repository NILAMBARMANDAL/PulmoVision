import math


class EarlyStopping:

    def __init__(
        self,
        patience=3,
        min_delta=0.0001,
        mode="min"
    ):

        if type(patience) is not int or patience < 1:

            raise ValueError(
                "Patience must be a positive integer"
            )

        if not math.isfinite(min_delta) or min_delta < 0:

            raise ValueError(
                "min_delta must be non-negative and finite"
            )

        if mode not in ("min", "max"):

            raise ValueError(
                "Mode must be min or max"
            )

        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode

        self.best_score = None
        self.best_epoch = None

        self.counter = 0
        self.early_stop = False

    def has_improved(self, score):

        if self.best_score is None:

            return True

        if self.mode == "min":

            return score < (
                self.best_score - self.min_delta
            )

        return score > (
            self.best_score + self.min_delta
        )

    def step(self, score, epoch):

        score = float(score)

        if not math.isfinite(score):

            raise ValueError(
                "Validation metric must be finite"
            )

        if self.early_stop:

            return False

        if self.has_improved(score):

            self.best_score = score
            self.best_epoch = epoch

            self.counter = 0

            return True

        self.counter += 1

        if self.counter >= self.patience:

            self.early_stop = True

        return False

    def state_dict(self):

        return {

            "patience": self.patience,

            "min_delta": self.min_delta,

            "mode": self.mode,

            "best_score": self.best_score,

            "best_epoch": self.best_epoch,

            "counter": self.counter,

            "early_stop": self.early_stop
        }

    def load_state_dict(self, state):

        self.patience = state["patience"]

        self.min_delta = state["min_delta"]

        self.mode = state["mode"]

        self.best_score = state["best_score"]

        self.best_epoch = state["best_epoch"]

        self.counter = state["counter"]

        self.early_stop = state["early_stop"]