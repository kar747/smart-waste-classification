# Smart Waste Classification Using CNN

## 1. Project Overview

This project focuses on classifying waste images into six categories using a Convolutional Neural Network (CNN). The goal is to explore how deep learning and computer vision can help identify different types of waste for smarter waste management.

## 2. Project Objectives

- Understand the main operations of CNN.
- Manually implement a CNN forward pass using Python and NumPy.
- Build and train custom CNN architectures using PyTorch.
- Compare two CNN architectures.
- Evaluate model performance using different evaluation metrics.
- Test the trained model on waste images.

## 3. Dataset

This project uses the TrashNet dataset.

**Dataset source:** https://github.com/garythung/trashnet

The dataset contains 2,527 images divided into six categories:

- Cardboard
- Glass
- Metal
- Paper
- Plastic
- Trash

### Dataset Split

| Dataset | Images |
|---|---:|
| Training | 1,768 |
| Validation | 379 |
| Testing | 380 |
| **Total** | **2,527** |

Images were resized to 64 × 64 pixels and converted to RGB format.

## 4. Implementation

### Part A: Manual CNN Forward Pass

The main CNN operations were manually implemented using NumPy:

- Convolution
- ReLU activation
- Max Pooling
- Flatten
- Dense Layer
- Softmax
- Cross-Entropy Loss

A small example image was used to demonstrate these operations.

### Part B: Custom CNN Using PyTorch

Two CNN architectures were developed and trained from newly initialized weights.

**Model 1: Baseline CNN**
- Two convolutional layers
- ReLU activation
- Max pooling
- Two fully connected layers

**Model 2: CNN with Additional Layer**
- Three convolutional layers
- ReLU activation
- Max pooling
- Dropout
- Fully connected layers

Both models were trained using a custom training loop and the Adam optimizer.

## 5. Experimental Results

Both models were trained for 10 epochs.

| Model | Test Accuracy | Test Loss |
|---|---:|---:|
| Model 1 | 65.00% | 0.9476 |
| Model 2 | 60.53% | 1.0564 |

Model 1 achieved better test accuracy than Model 2 in this experiment.

## 6. Evaluation

The project includes:

- Training and validation loss graphs
- Training and validation accuracy graphs
- Confusion matrix
- Classification report
- Sample predictions
- Learned convolutional filters
- Feature map visualization

## 7. Technologies Used

- Python
- NumPy
- PyTorch
- Matplotlib
- Scikit-learn
- Google Colab

## 8. How to Run

1. Open the project notebook in Google Colab.
2. Install or import the required libraries.
3. Download the TrashNet dataset using the source link above.
4. Run the notebook cells in order.
5. Train the CNN models and evaluate their performance.

## 9. Project Status

The manual CNN implementation, model training, model comparison, and initial evaluation have been completed. Real-world image inference and final documentation are still in progress.

## 10. References

- TrashNet Dataset: https://github.com/garythung/trashnet
- PyTorch Documentation: https://pytorch.org/docs/
- NumPy Documentation: https://numpy.org/doc/

## 11. AI Assistance

AI tools were used for learning CNN concepts, understanding implementation steps, debugging code, and improving project documentation. The implementation and experimental results were reviewed and executed by the student.


still doing.................................................................................................
