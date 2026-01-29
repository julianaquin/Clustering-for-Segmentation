# main.py

import numpy as np
import pandas as pd
from ucimlrepo import fetch_ucirepo
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import TruncatedSVD


from src.config import RANDOM_STATE 
from src.preprocess import build_preprocessor
from src.training import *
from src.evaluate import *

# Run experiments for different datasets

def run_airbnb():
    print("Running Airbnb market segmentation")

    # dataset in folder data/
    df = pd.read_csv("data/listings.csv")

    # feature selection
    categorical_features = [
        "room_type",
        "property_type",
        "instant_bookable"
    ]
    text_features = ["description"]
    numerical_features = [
        "accommodates",
        "bedrooms",
        "minimum_nights",
        "availability_365",
        "number_of_reviews",
        "review_scores_rating",
    ]

    MARKET_COLUMNS = numerical_features + categorical_features + text_features  
    df_market = df[MARKET_COLUMNS].copy()   

    # Preprocessing
    preprocessor = build_preprocessor(df_market, text_features)

    X_train, X_val = train_test_split(
        df_market,
        test_size=0.2,
        random_state=RANDOM_STATE
    )

    # Fit and transform
    X_train_t = preprocessor.fit_transform(X_train)
    X_val_t   = preprocessor.transform(X_val)

    # Tune and Train KMeans
    best_k, _ = tune_kmeans(X_train_t)
    model = train_final_kmeans(X_train_t, best_k)

    metrics = evaluate_clustering(model, X_val_t)
    save_metrics(metrics, "airbnb_kmeans.json")

    # GMM

    svd_global = TruncatedSVD(
    n_components=50,
    random_state=RANDOM_STATE)

    X_train_reduced = svd_global.fit_transform(X_train_t)
    X_val_reduced   = svd_global.transform(X_val_t)

    best_cov, best_k_gmm, _ = tune_gmm(X_train_reduced)
    gmm = train_final_gmm(X_train_reduced, best_cov, best_k_gmm)
    gmm_metrics = evaluate_clustering(gmm, X_val_reduced)
    save_metrics(gmm_metrics, "Airbnb_gmm.json")

    print("Airbnb results:", metrics)


def run_online_retail():
    print("Running Online Retail customer segmentation")
    # fetch dataset
    online_retail = fetch_ucirepo(id=352)
    df = online_retail.data.features

    # some preprocessing
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    snapshot_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)
    df = df.dropna(subset=["CustomerID"])
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]

    # create total price
    df["TotalPrice"] = df["Quantity"] * df["UnitPrice"]

    # RFM features
    rfm = (
    df.groupby("CustomerID")
      .agg(Recency=("InvoiceDate", lambda x: (snapshot_date - x.max()).days),
        Frequency=("InvoiceDate", "count"),
        Monetary=("TotalPrice", "sum")))

    rfm["Frequency"] = np.log1p(rfm["Frequency"])
    rfm["Monetary"] = np.log1p(rfm["Monetary"])

    X_train, X_val = train_test_split(
        rfm,
        test_size=0.2,
        random_state=RANDOM_STATE
    )

    # Preprocessing
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val   = scaler.transform(X_val)

    # KMeans
    best_k, _ = tune_kmeans(X_train)
    model = train_final_kmeans(X_train, best_k)

    metrics = evaluate_clustering(model, X_val)
    save_metrics(metrics, "retail_kmeans.json")

    # GMM
    best_cov, best_k_gmm, _ = tune_gmm(X_train)
    gmm = train_final_gmm(X_train, best_cov, best_k_gmm)
    gmm_metrics = evaluate_clustering(gmm, X_val)
    save_metrics(gmm_metrics, "retail_gmm.json")

    print("Retail results:", metrics)


def run_wine():
    print("Running Wine dataset (GMM-favorable case)")

    data = load_wine()
    X = pd.DataFrame(data.data, columns=data.feature_names)

    X_train, X_val = train_test_split(
        X,
        test_size=0.2,
        random_state=RANDOM_STATE
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val   = scaler.transform(X_val)

    # KMeans
    best_k, _ = tune_kmeans(X_train)
    kmeans = train_final_kmeans(X_train, best_k)
    km_metrics = evaluate_clustering(kmeans, X_val)
    save_metrics(km_metrics, "wine_kmeans.json")

    # GMM
    best_cov, best_k_gmm, _ = tune_gmm(X_train)
    gmm = train_final_gmm(X_train, best_cov, best_k_gmm)
    gmm_metrics = evaluate_clustering(gmm, X_val)
    save_metrics(gmm_metrics, "wine_gmm.json")

    print("Wine KMeans:", km_metrics)
    print("Wine GMM:", gmm_metrics)


if __name__ == "__main__":
    run_airbnb()
    run_online_retail()
    run_wine()