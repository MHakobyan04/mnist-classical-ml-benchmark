import os
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.decomposition import PCA


def fetch_and_preprocess_mnist(variance_threshold: float = 0.95) -> tuple:
    """
    Fetches the MNIST dataset from OpenML, normalizes pixel values,
    and applies PCA to retain the specified variance.

    Args:
        variance_threshold (float): The amount of variance to keep (default 0.95).

    Returns:
        tuple: A tuple containing the reduced feature matrix (X_reduced) and labels (y).
    """
    print("Fetching MNIST-784 dataset...")
    mnist = fetch_openml('mnist_784', version=1, as_frame=False, parser='auto')

    X = mnist["data"]
    y = mnist["target"].astype(np.uint8)

    print("Normalizing pixel values...")
    X_normalized = X / 255.0

    print(f"Applying PCA to retain {variance_threshold * 100}% variance...")
    pca = PCA(n_components=variance_threshold)
    X_reduced = pca.fit_transform(X_normalized)

    print(f"Dimensionality reduced from {X.shape[1]} to {pca.n_components_} components.")

    return X_reduced, y


def save_processed_data(X: np.ndarray, y: np.ndarray, output_dir: str = '../data/processed'):
    """
    Saves the processed numpy arrays to the specified directory.
    """
    os.makedirs(output_dir, exist_ok=True)

    np.save(os.path.join(output_dir, 'X_reduced.npy'), X)
    np.save(os.path.join(output_dir, 'y_labels.npy'), y)

    print(f"Data successfully saved to {output_dir}")


# This block allows the script to be run directly from the terminal
if __name__ == "__main__":
    X_processed, y_processed = fetch_and_preprocess_mnist()
    save_processed_data(X_processed, y_processed)