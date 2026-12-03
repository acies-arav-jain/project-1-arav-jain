
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score


def score_classifier(y_true: list[str], y_pred: list[str], labels: list[str]):
    accuracy = accuracy_score(y_true, y_pred)

    macro_f1 = f1_score(
        y_true,
        y_pred,
        labels=labels,
        average="macro",
        zero_division=0,
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        zero_division=0,
    )

    predictions_for_matrix = [
        prediction if prediction in labels else "INVALID"
        for prediction in y_pred
    ]

    matrix_labels = list(labels)

    if "INVALID" not in matrix_labels:
        matrix_labels.append("INVALID")

    matrix = confusion_matrix(
        y_true,
        predictions_for_matrix,
        labels=matrix_labels,
    )

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "classification_report": report,
        "confusion_matrix": matrix,
        "matrix_labels": matrix_labels,
    }
