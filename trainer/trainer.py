"""Training pipeline: evaluate on a hold-out split and retrain on full data."""
from pathlib import Path
import joblib
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from trainer.data import load_data
from trainer.preprocessing import preprocess
from trainer.model import EnsembleRegressor, build_random_forest, build_gradient_boosting

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"


def evaluate(model_name: str, model, X_train, X_val, y_train, y_val, X=None, y=None, cv: int = 5):
    train_pred = model.predict(X_train)
    val_pred = model.predict(X_val)

    metrics = {
        "train_rmse_log": float(np.sqrt(mean_squared_error(y_train, train_pred))),
        "val_rmse_log": float(np.sqrt(mean_squared_error(y_val, val_pred))),
        "val_mae_log": float(mean_absolute_error(y_val, val_pred)),
        "val_r2": float(r2_score(y_val, val_pred)),
    }
    if X is not None and y is not None:
        cv_scores = cross_val_score(model, X, y, cv=cv, scoring="neg_root_mean_squared_error")
        metrics["cv_rmse_log"] = float(-cv_scores.mean())
        metrics["cv_rmse_std"] = float(cv_scores.std())

    print(f"=== {model_name} ===")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")
    return metrics


def run(data_dir=None, output_dir=None, test_size: float = 0.2, random_state: int = 42, cv: int = 5):
    output_dir = Path(output_dir) if output_dir else ARTIFACTS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    print(">> Loading data...")
    train_df, test_df = load_data(data_dir)
    print(f"   Train: {train_df.shape} | Test: {test_df.shape}")

    print(">> Preprocessing...")
    X, X_test, y, test_ids, _ = preprocess(train_df, test_df)
    print(f"   X: {X.shape} | X_test: {X_test.shape}")

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    print(">> Training Random Forest (validation)...")
    rf = build_random_forest().fit(X_train, y_train)
    evaluate("Random Forest", rf, X_train, X_val, y_train, y_val, X, y, cv=cv)

    print(">> Training Gradient Boosting (validation)...")
    gb = build_gradient_boosting().fit(X_train, y_train)
    evaluate("Gradient Boosting", gb, X_train, X_val, y_train, y_val, X, y, cv=cv)

    print(">> Retraining ensemble on full training data...")
    ensemble = EnsembleRegressor().fit(X, y)

    model_path = output_dir / "ensemble.joblib"
    joblib.dump({"model": ensemble, "columns": list(X.columns)}, model_path)
    print(f">> Saved model to {model_path}")

    return ensemble, X_test, test_ids, output_dir
