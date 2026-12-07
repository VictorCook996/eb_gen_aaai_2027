# Import necessary libraries
import numpy as np
from sklearn.neighbors import KNeighborsClassifier

def label_vectors(labeled_vectors, labels, new_vectors, n_neighbors=3):
    """
    Associates labels to new vectors based on a set of labeled vectors using KNN.

    Parameters:
    - labeled_vectors: numpy array of shape (n_samples, n_features) containing the labeled vectors.
    - labels: numpy array of shape (n_samples,) containing the labels for the labeled vectors.
    - new_vectors: numpy array of shape (n_new_samples, n_features) containing the new vectors to label.
    - n_neighbors: int, optional (default=3) number of neighbors to use for KNN.

    Returns:
    - predicted_labels: numpy array of shape (n_new_samples,) containing the predicted labels for the new vectors.
    """
    # Initialize the KNN classifier
    knn = KNeighborsClassifier(n_neighbors=n_neighbors)

    # Train the classifier
    knn.fit(labeled_vectors, labels)

    # Predict labels for the new vectors
    predicted_labels = knn.predict(new_vectors)

    return predicted_labels

