
"""Prediction function for waste classification."""

import torch


def predict_image(model, image, classes, device):

    model.eval()

    image = image.unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(image)
        probabilities = torch.softmax(output, dim=1)

        predicted_index = probabilities.argmax(dim=1).item()
        confidence = probabilities[0][predicted_index].item()

    predicted_class = classes[predicted_index]

    return predicted_class, confidence

