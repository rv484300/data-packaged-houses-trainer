"""CLI entry points for train + predict."""
import argparse
from pathlib import Path
import joblib
import pandas as pd

from trainer.data import load_data
from trainer.preprocessing import preprocess
from trainer.trainer import run, ARTIFACTS_DIR


def main():
    parser = argparse.ArgumentParser(description="Train the houses ensemble model and write a Kaggle submission.")
    parser.add_argument("--data-dir", default=None, help="Folder containing train.csv and test.csv")
    parser.add_argument("--output-dir", default=None, help="Where to save model + submission")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--cv", type=int, default=5)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    ensemble, X_test, test_ids, output_dir = run(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        test_size=args.test_size,
        random_state=args.random_state,
        cv=args.cv,
    )

    predictions = ensemble.predict(X_test)
    submission = pd.DataFrame({"Id": test_ids, "SalePrice": predictions})
    submission_path = Path(output_dir) / "submission.csv"
    submission.to_csv(submission_path, index=False)

    print(f">> Submission saved to {submission_path}")
    print(f"   mean: ${predictions.mean():,.0f} | min: ${predictions.min():,.0f} | max: ${predictions.max():,.0f}")


def predict():
    parser = argparse.ArgumentParser(description="Load a trained ensemble and write predictions for test.csv.")
    parser.add_argument("--model", default=str(ARTIFACTS_DIR / "ensemble.joblib"))
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--output", default=str(ARTIFACTS_DIR / "submission.csv"))
    args = parser.parse_args()

    bundle = joblib.load(args.model)
    model = bundle["model"]

    train_df, test_df = load_data(args.data_dir)
    _, X_test, _, test_ids, _ = preprocess(train_df, test_df)

    predictions = model.predict(X_test)
    pd.DataFrame({"Id": test_ids, "SalePrice": predictions}).to_csv(args.output, index=False)
    print(f">> Wrote {args.output}")


if __name__ == "__main__":
    main()
