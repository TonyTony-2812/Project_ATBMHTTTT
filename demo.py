"""Predict attack families offline using a model produced by this project."""
import argparse
import csv as csv_module
import pickle
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from train import BENIGN, scores


def predict(model_path, csv):
    try:
        artifact = joblib.load(model_path)
    except (OSError, ValueError, KeyError, EOFError, ImportError, AttributeError, pickle.UnpicklingError) as exc:
        raise ValueError(f"Cannot read trusted model artifact: {model_path}") from exc
    if not isinstance(artifact, dict) or not {"model", "columns", "cutoff"} <= artifact.keys():
        raise ValueError("Invalid model artifact structure.")
    columns = artifact["columns"]
    model = artifact["model"]
    cutoff = artifact["cutoff"]
    classes = getattr(model, "classes_", None)
    if (not isinstance(columns, list) or not columns or
            any(not isinstance(column, str) for column in columns) or len(set(columns)) != len(columns) or
            not isinstance(cutoff, (int, float)) or not 0 <= cutoff <= 1 or
            not callable(getattr(model, "predict_proba", None)) or
            not isinstance(classes, np.ndarray) or classes.ndim != 1 or len(classes) < 2 or BENIGN not in classes):
        raise ValueError("Invalid model artifact structure.")
    try:
        with csv.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv_module.reader(handle, strict=True)
            headers = next(reader, [])
            if not headers or any(not header.strip() for header in headers) or len(headers) != len(set(headers)):
                raise ValueError("Input CSV must have non-empty, unique headers.")
            missing = sorted(set(columns) - set(headers))
            if missing:
                raise ValueError(f"Missing input columns: {', '.join(missing)}")
            for row in reader:
                if row and len(row) != len(headers):
                    raise ValueError(f"Input CSV row ending on line {reader.line_num} has the wrong number of fields.")
            handle.seek(0)
            frame = pd.read_csv(handle)
    except (OSError, UnicodeError, csv_module.Error) as exc:
        raise ValueError(f"Cannot read input CSV: {csv}") from exc
    frame[columns] = frame[columns].apply(pd.to_numeric, errors="coerce")
    if frame.empty or not np.isfinite(frame[columns]).to_numpy().all():
        raise ValueError("Input must have at least one row and finite numeric features.")
    if frame[columns].abs().gt(np.finfo("float32").max).to_numpy().any():
        raise ValueError("Input features must fit within the float32 range.")
    score, family = scores(model, frame, columns)
    result = pd.DataFrame(dict(flow=np.arange(1, len(frame) + 1),
                               attack_score=score, predicted=np.where(score >= cutoff, family, BENIGN)))
    if "family" in frame:
        result["expected"] = frame["family"]
        result["correct"] = result["predicted"].eq(result["expected"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Trusted local .joblib produced by train.py")
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        result = predict(args.model, args.input)
        if args.output:
            if args.output.exists() and any(args.output.samefile(source) for source in (args.model, args.input)):
                raise ValueError("Output must be different from the input CSV and model artifact.")
            result.to_csv(args.output, index=False)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(result.to_string(index=False, max_rows=24, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
