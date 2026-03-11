# MNIST Classical Machine Learning Benchmark

This repository demonstrates a complete, production-ready machine learning pipeline for handwritten digit classification using the classic MNIST dataset. Before scaling to Deep Learning and Convolutional Neural Networks (CNNs), this project establishes a robust benchmark using highly optimized classical machine learning techniques.

## Project Architecture & Pipeline

* **Data Ingestion:** Fetching the raw MNIST-784 dataset using `scikit-learn` and isolating the 28x28 pixel features.
* **Dimensionality Reduction (PCA):** Compressing the 784-dimensional feature space while strictly retaining 95% of the statistical variance. This reduces the feature count to approximately 154 components, drastically improving computational efficiency.
* **Modeling:** Implementing a Random Forest Classifier ensemble to capture complex non-linear patterns.
* **Hyperparameter Optimization:** Utilizing `RandomizedSearchCV` with cross-validation to fine-tune tree depth, estimators count, and split criteria.
* **Error Analysis:** A dedicated module for the visual inspection of misclassified data points to separate algorithmic limitations from human error (e.g., ambiguous handwriting).

## Model Selection Justification: Why Random Forest?

When establishing a classical machine learning baseline, selecting the right algorithm is crucial. The technical rationale behind choosing Random Forest includes:

* **Handling Non-linearity:** Algorithms like Logistic Regression struggle with the non-linear boundaries of raw pixel data. Tree-based ensembles naturally map complex, non-linear relationships without manual feature engineering.
* **Computational Efficiency vs. SVM:** Support Vector Machines (SVM) with an RBF kernel have a cubic time complexity (O(n^3)), making them prohibitively slow for 70,000 images. Random Forest parallelizes the training process across available CPU cores (`n_jobs=-1`), training in a fraction of the time.
* **Overfitting Mitigation:** A single Decision Tree on PCA-reduced data is prone to severe overfitting. The Random Forest algorithm stabilizes variance through bagging and feature randomness.

## Repository Structure

* `data/` - Placeholder for raw and processed datasets (files ignored in version control for security).
* `models/` - Directory for serialized, deployment-ready models (`.pkl` format).
* `notebooks/` 
    * `01_data_exploration_and_pca.ipynb`: Data loading, visual exploration, and PCA compression.
    * `02_classical_ml_training.ipynb`: Baseline training and `RandomizedSearchCV` optimization.
    * `03_error_analysis.ipynb`: Visual mapping of model misclassifications.
* `src/` - Modular, reusable Python scripts (`data_prep.py`, `evaluate.py`) for pipeline automation.
* `Dockerfile` - Containerization instructions for isolated environment execution.

## How to Run Locally

* Clone this repository to your local machine.
* Install the required dependencies:
  `pip install -r requirements.txt`
* Execute the modular scripts in the `src/` directory or run the Jupyter notebooks sequentially.

## Running with Docker

To ensure complete reproducibility across different operating systems, this project is containerized.
* Build the Docker image:
  `docker build -t mnist-ml-benchmark .`
* Run the container and launch the Jupyter Server:
  `docker run -p 8888:8888 mnist-ml-benchmark`

## Results & Key Findings

* **Optimized Model Accuracy:** ~95.0% on unseen test data.
* **Error Analysis Insight:** Visual inspection explicitly confirms that the vast majority of misclassifications stem from highly ambiguous human handwriting (e.g., distinguishing a poorly drawn '4' from a '9'), proving the model's structural integrity.