"""Batch inference: python predict.py --input input.csv --output predictions.csv"""
import argparse
import joblib
import pandas as pd
from src.config import ARTIFACTS, INPUT_COLUMNS, ID_COLUMN
from src.validation import validate_frame

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Input CSV path")
    parser.add_argument("--output", required=True, help="Output CSV path")
    args = parser.parse_args()
    data = pd.read_csv(args.input)
    validate_frame(data)
    model = joblib.load(ARTIFACTS / "network_latency_pipeline.joblib")
    result = pd.DataFrame({
        ID_COLUMN: data[ID_COLUMN] if ID_COLUMN in data else [f"row_{i+1}" for i in range(len(data))],
        "prediction": model.predict(data[INPUT_COLUMNS]).astype(int)
    })
    result.to_csv(args.output, index=False)
    print(f"Saved {len(result)} predictions to {args.output}")

if __name__ == "__main__":
    main()
