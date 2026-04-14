"""Data loading utilities for the houses trainer package."""
from pathlib import Path
import pandas as pd

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data-houses-kaggle-competition" / "data"


def get_data_dir(data_dir=None) -> Path:
    if data_dir is None:
        return DEFAULT_DATA_DIR
    return Path(data_dir)


def load_train(data_dir=None) -> pd.DataFrame:
    return pd.read_csv(get_data_dir(data_dir) / "train.csv")


def load_test(data_dir=None) -> pd.DataFrame:
    return pd.read_csv(get_data_dir(data_dir) / "test.csv")


def load_data(data_dir=None):
    return load_train(data_dir), load_test(data_dir)
