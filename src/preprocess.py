# src/preprocess.py

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder,
    FunctionTransformer
)
from sklearn.impute import SimpleImputer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from .config import *


def cleaning_text(chars):
    """Basic text cleaning: fill NaNs, lowercase, remove newlines"""
    return chars.fillna("").astype(str).str.lower().str.replace("\n", " ")

def build_text_preprocessing(text_features):
    """Build text preprocessing pipelines for ColumnTransformer"""
    transformers = []

    for feature in text_features:
        pipeline = Pipeline([
            ("cleaning", FunctionTransformer(cleaning_text)),
            ("vectorizer", TfidfVectorizer(
                max_features=300,
                stop_words="english"
            )),
            ("svd", TruncatedSVD(
                n_components=20,
                random_state=RANDOM_STATE
            ))
        ]) 

        transformers.append(
            (feature, pipeline, feature)
        )

    return transformers


def build_preprocessor(df, text_features):
    """Build ColumnTransformer dynamically from df"""
    numerical_features = df.select_dtypes(include="number").columns.tolist()

    categorical_features = df.select_dtypes(include=["object", "bool"]).columns.tolist()

    categorical_features = [col for col in categorical_features if col not in text_features]

    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    text_transformers = build_text_preprocessing(text_features)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipeline, numerical_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            *text_transformers
        ]
    )

    return preprocessor

