# src/evaluate.py

import json
import numpy as np
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture

from .config import RESULTS_DIR


def evaluate_clustering(model, X_eval):
    """Evaluate clustering model using silhouette score"""
    metrics = {}


    labels = model.predict(X_eval)
    metrics["silhouette"] = silhouette_score(X_eval, labels)
    
    # For GMM also compute BIC
    if isinstance(model, GaussianMixture):
        metrics["bic"] = model.bic(X_eval)

    return metrics


def save_metrics(metrics, filename="metrics.json"):
    """Save evaluation metrics to a JSON file"""
    path = RESULTS_DIR + filename
    with open(path, "w") as f:
        json.dump(metrics, f, indent=4)