"""Preprocessing pipeline for the House Prices dataset."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

HIGH_NULL_THRESHOLD = 0.80


def split_features_target(train: pd.DataFrame, test: pd.DataFrame):
    train_ids = train["Id"]
    test_ids = test["Id"]
    y = np.log1p(train["SalePrice"])

    train_features = train.drop(["Id", "SalePrice"], axis=1)
    test_features = test.drop(["Id"], axis=1)
    return train_ids, test_ids, y, train_features, test_features


def drop_high_null_columns(df: pd.DataFrame, threshold: float = HIGH_NULL_THRESHOLD):
    to_drop = [c for c in df.columns if df[c].isnull().mean() > threshold]
    return df.drop(to_drop, axis=1), to_drop


def impute_missing(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    cat_cols = df.select_dtypes(include=["object"]).columns
    for col in cat_cols:
        df[col] = df[col].fillna("None")

    num_cols = df.select_dtypes(include=[np.number]).columns
    for col in num_cols:
        df[col] = df[col].fillna(df[col].median())
    return df


def encode_categoricals(df: pd.DataFrame):
    df = df.copy()
    encoders = {}
    for col in df.select_dtypes(include=["object"]).columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le
    return df, encoders


def preprocess(train: pd.DataFrame, test: pd.DataFrame):
    """Full preprocessing: returns X_train, X_test, y, test_ids, encoders."""
    train_ids, test_ids, y, train_features, test_features = split_features_target(train, test)

    ntrain = train_features.shape[0]
    all_data = pd.concat([train_features, test_features], axis=0, ignore_index=True)

    all_data, _ = drop_high_null_columns(all_data)
    all_data = impute_missing(all_data)
    all_data, encoders = encode_categoricals(all_data)

    X = all_data.iloc[:ntrain].reset_index(drop=True)
    X_test = all_data.iloc[ntrain:].reset_index(drop=True)

    return X, X_test, y, test_ids, encoders
