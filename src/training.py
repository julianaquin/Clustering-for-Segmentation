# src/training.py

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import KFold
from sklearn.metrics import silhouette_score
from .config import *

# K Means

def tune_kmeans(X_train_t):
    """Cross-validate K-Means tuning using silhouette score"""
    kf = KFold(
        n_splits=3,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    cv_scores = {}

    for k in K_RANGE:
        fold_scores = []

        for train_idx, val_idx in kf.split(X_train_t):
            X_tr, X_va = X_train_t[train_idx], X_train_t[val_idx]

            model = MiniBatchKMeans(
                n_clusters=k,
                random_state=RANDOM_STATE,
                batch_size=2048
            )

            labels_va = model.fit_predict(X_va)
            score = silhouette_score(X_va, labels_va)
            fold_scores.append(score)

        cv_scores[k] = np.mean(fold_scores)

    best_k = max(cv_scores, key=cv_scores.get)
    return best_k, cv_scores


def train_final_kmeans(X_train_t, k):
    """Train final K-Means model"""
    model = MiniBatchKMeans(
        n_clusters=k,
        random_state=RANDOM_STATE,
        batch_size=2048
    )
    model.fit(X_train_t)
    return model


# GMM


def tune_gmm(X_train):
    """Cross-validate GMM tuning using BIC score"""

    kf = KFold(
        n_splits=3,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    gmm_results = {}

    for cov in ['full', 'diag', 'tied', 'spherical']:
        for k in K_RANGE:
            fold = []

            for train_index, val_index in kf.split(X_train):
                X_trai, X_va = X_train[train_index], X_train[val_index]

                gmm = GaussianMixture(n_components=k, covariance_type=cov, random_state=42)
                gmm.fit(X_trai)
                score = gmm.bic(X_va)
                fold.append(score)

            mean_score = np.mean(fold)
            gmm_results[(cov, k)] = mean_score

    best_cov, best_k_gmm= min(gmm_results, key=gmm_results.get)
    return best_cov, best_k_gmm, gmm_results


def train_final_gmm(X_train_reduced, best_cov, best_k_gmm):
    """Train final GMM model"""
    best_gmm_model = GaussianMixture(n_components=best_k_gmm, covariance_type=best_cov, random_state=42)  
    best_gmm_model.fit(X_train_reduced)


    return best_gmm_model