import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score
)


class MetricsCalculator:

    @staticmethod
    def calculate(
        y_true,
        y_prob,
        threshold=0.5
    ):

        y_true = np.asarray(
            y_true
        ).reshape(-1)

        y_prob = np.asarray(
            y_prob,
            dtype=np.float64
        ).reshape(-1)

        # Validate input lengths

        if len(y_true) != len(y_prob):

            raise ValueError(
                "Labels and probabilities must "
                "have equal lengths"
            )

        if len(y_true) == 0:

            raise ValueError(
                "Cannot calculate metrics "
                "for empty inputs"
            )

        # Validate threshold

        if not 0 <= threshold <= 1:

            raise ValueError(
                "Threshold must be between 0 and 1"
            )

        # Validate labels

        if not np.isin(y_true, [0, 1]).all():

            raise ValueError(
                "Labels must contain only 0 and 1"
            )

        # Validate probabilities

        if not np.isfinite(y_prob).all():

            raise ValueError(
                "Probabilities contain NaN "
                "or infinity"
            )

        if np.any(
            (y_prob < 0) | (y_prob > 1)
        ):

            raise ValueError(
                "Probabilities must be between "
                "0 and 1"
            )

        if np.unique(y_true).size != 2:

            raise ValueError(
                "Both classes are required "
                "for complete evaluation"
            )

        y_true = y_true.astype(np.int64)

        # Convert probabilities into predictions

        y_pred = (
            y_prob >= threshold
        ).astype(np.int64)

        # Confusion matrix

        tn, fp, fn, tp = confusion_matrix(

            y_true,

            y_pred,

            labels=[0, 1]

        ).ravel()

        # Classification metrics

        accuracy = accuracy_score(
            y_true,
            y_pred
        )

        precision = precision_score(
            y_true,
            y_pred,
            zero_division=0
        )

        recall = recall_score(
            y_true,
            y_pred,
            zero_division=0
        )

        specificity = tn / (tn + fp)

        f1 = f1_score(
            y_true,
            y_pred,
            zero_division=0
        )

        balanced_accuracy = (
            recall + specificity
        ) / 2

        # Threshold-independent metrics

        auc = roc_auc_score(
            y_true,
            y_prob
        )

        average_precision = (
            average_precision_score(
                y_true,
                y_prob
            )
        )

        return {

            "accuracy": float(accuracy),

            "precision": float(precision),

            "recall": float(recall),

            "specificity": float(specificity),

            "f1": float(f1),

            "balanced_accuracy": float(
                balanced_accuracy
            ),

            "auc": float(auc),

            "average_precision": float(
                average_precision
            ),

            "TP": int(tp),

            "TN": int(tn),

            "FP": int(fp),

            "FN": int(fn),

            "threshold": float(threshold),

            "total_samples": int(len(y_true))
        }