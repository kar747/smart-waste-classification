
"""Evaluation metrics for waste classification models."""

import torch
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    f1_score
)


def evaluate_model(model, loader, criterion, device, classes):

    model.eval()

    total_loss = 0
    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)

            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    average_loss = total_loss / len(all_labels)
    accuracy = accuracy_score(all_labels, all_predictions)
    macro_f1 = f1_score(
        all_labels, all_predictions, average="macro"
    )

    cm = confusion_matrix(
        all_labels, all_predictions
    )

    report = classification_report(
        all_labels,
        all_predictions,
        target_names=classes,
        zero_division=0
    )

    return average_loss, accuracy, macro_f1, cm, report
