import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix


def evaluate_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Calculates and prints the accuracy score of the predictions.

    Args:
        y_true (np.ndarray): The actual true labels.
        y_pred (np.ndarray): The predicted labels by the model.

    Returns:
        float: The calculated accuracy score.
    """
    accuracy = accuracy_score(y_true, y_pred)
    print(f"Model Accuracy: {accuracy * 100:.2f}%")
    return accuracy


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, title: str = 'Confusion Matrix'):
    """
    Generates and displays a styled confusion matrix using Seaborn.
    """
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=range(10), yticklabels=range(10))

    plt.title(title)
    plt.xlabel('Predicted Digit')
    plt.ylabel('Actual Digit')
    plt.tight_layout()
    plt.show()