"""Train on each source year and evaluate in-domain and across years."""
import argparse
import json
import os
import platform
import tracemalloc
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import ks_2samp
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer
from threadpoolctl import threadpool_limits

from prepare import CORE, FEATURES, PREPARED

RESULTS = Path(__file__).resolve().parent / "results"
SEEDS = (11, 22, 33)
BENIGN = "Benign"
SPLIT_SEED = 2027


def split_groups(frame):
    groups = frame[["year", "file", "block"]].assign(seed=SPLIT_SEED)
    hashes = pd.util.hash_pandas_object(groups, index=False)
    return pd.cut(hashes % 100, [-1, 69, 84, 99], labels=["train", "validation", "test"])


def samples(train_limit, eval_limit):
    usable = {}
    coverage = []
    rng = np.random.default_rng(SPLIT_SEED)
    parquet = pq.ParquetFile(PREPARED / "flows.parquet")
    for batch in parquet.iter_batches(batch_size=150_000):
        frame = batch.to_pandas()
        frame["split"] = split_groups(frame)
        coverage.append(frame.groupby(["year", "split", "family", "shared"], observed=True).size())
        frame["order"] = rng.random(len(frame))
        for (year, split), group in frame.groupby(["year", "split"], observed=True):
            limit = train_limit * 3 if split == "train" else eval_limit
            if split == "train":
                # Keep uncommon families available for each seeded training sample.
                limit = min(train_limit * 3, 250_000)
                current = pd.concat([usable.get((year, split), group.iloc[:0]), group])
                usable[year, split] = (
                    current.sort_values("order").groupby("family", sort=False).head(limit)
                )
            else:
                if split == "test":
                    group = group.loc[~group["shared"]]
                current = pd.concat([usable.get((year, split), group.iloc[:0]), group])
                usable[year, split] = current.nsmallest(limit, "order")
    for year in (2017, 2018):
        for split in ("train", "validation", "test"):
            frame = usable.get((year, split))
            if frame is None:
                raise ValueError(f"{year} {split} has no rows after split and filtering.")
            benign = frame["family"].eq(BENIGN)
            if not benign.any() or benign.all():
                raise ValueError(f"{year} {split} requires both benign and attack rows.")
    return usable, pd.concat(coverage).groupby(level=[0, 1, 2, 3], observed=True).sum().rename("rows")


def training_sample(frame, limit, seed):
    rare = frame.groupby("family", group_keys=False).sample(n=1, random_state=seed)
    # Cap each family and give minority families representation without duplicating flows.
    guaranteed = []
    for _, group in frame.groupby("family"):
        guaranteed.append(group.sample(n=min(len(group), limit // (2 * len(rare))), random_state=seed))
    chosen = pd.concat(guaranteed)
    remaining = frame.loc[~frame["hash"].isin(chosen["hash"])]
    return pd.concat([chosen, remaining.sample(n=min(len(remaining), limit - len(chosen)), random_state=seed)])


def scores(model, frame, columns):
    probability = model.predict_proba(frame[columns])
    classes = model.classes_
    attack = classes != BENIGN
    return probability[:, attack].sum(axis=1).clip(0, 1), classes[attack][probability[:, attack].argmax(axis=1)]


def threshold(y, score):
    truth = y != BENIGN
    thresholds = np.linspace(0.01, 0.99, 99)
    order = np.argsort(score)
    below = np.searchsorted(score[order], thresholds)
    positives = np.r_[0, np.cumsum(truth[order])]
    fn = positives[below]
    tp = positives[-1] - fn
    tn = below - fn
    fp = len(score) - below - tp
    errors = fp + fn
    attack_f1 = np.divide(2 * tp, 2 * tp + errors, out=np.zeros(len(tp)), where=(2 * tp + errors) > 0)
    benign_f1 = np.divide(2 * tn, 2 * tn + errors, out=np.zeros(len(tn)), where=(2 * tn + errors) > 0)
    index = max(range(len(thresholds)), key=lambda i: (attack_f1[i] + benign_f1[i], i))
    return thresholds[index]


def calibration(truth, score, bins=10):
    bucket = np.minimum((score * bins).astype(int), bins - 1)
    rows = []
    for index in range(bins):
        mask = bucket == index
        if mask.any():
            rows.append((index, int(mask.sum()), float(score[mask].mean()), float(truth[mask].mean())))
    error = sum(count * abs(mean - rate) for _, count, mean, rate in rows) / len(score)
    return error, rows


def estimate_interval(frame, labels, seed):
    counts = []
    for _, group in frame.groupby(["file", "block"]):
        subset = group[group["family"].isin(labels)]
        prediction = subset["prediction"].where(subset["prediction"].isin(labels), "Other")
        counts.append(confusion_matrix(subset["family"], prediction, labels=labels + ["Other"]))
    counts = np.asarray(counts)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(300):
        matrix = counts[rng.integers(0, len(counts), len(counts))].sum(axis=0)
        true_positive = matrix.diagonal()[:-1]
        denominator = (matrix.sum(axis=0) + matrix.sum(axis=1))[:-1]
        per_family = np.divide(2 * true_positive, denominator,
                               out=np.zeros(len(labels)), where=denominator > 0)
        values.append(per_family.mean())
    return np.quantile(values, [0.025, 0.975]).tolist()


def evaluate(test, model, columns, cutoff, pair_labels, seed, save):
    start = perf_counter()
    score, family = scores(model, test, columns)
    seconds = perf_counter() - start
    truth = test["family"].to_numpy() != BENIGN
    alert = score >= cutoff
    prediction = np.where(alert, family, BENIGN)
    error, bins = calibration(truth, score)
    common = test["family"].isin(pair_labels)
    novel = ~test["family"].isin(model.classes_)
    predicted = test[["file", "block", "hash", "label", "family"]].copy()
    predicted["prediction"] = prediction
    predicted["score"] = score
    predicted.to_parquet(save, index=False)
    matrix_labels = sorted(set(model.classes_) | set(test["family"]))
    matrix = confusion_matrix(test["family"], prediction, labels=matrix_labels)
    interval = estimate_interval(predicted, pair_labels, seed) if seed == SEEDS[0] else [None, None]
    return dict(rows=len(test), common_rows=int(common.sum()), labels=pair_labels,
                macro_f1=f1_score(test.loc[common, "family"], prediction[common],
                                  labels=pair_labels, average="macro", zero_division=0),
                attack_macro_f1=f1_score(truth, alert, average="macro"),
                fpr=float(alert[~truth].mean()), ece=error, auroc=roc_auc_score(truth, score),
                novel={str(name): dict(rows=int(mask.sum()), detection=float(alert[mask].mean()))
                       for name in sorted(test.loc[novel, "family"].unique())
                       if (mask := test["family"].eq(name).to_numpy()).any()},
                matrix=matrix.tolist(), matrix_labels=matrix_labels, calibration=bins,
                interval=interval, predict_seconds=seconds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-limit", type=int, default=80_000)
    parser.add_argument("--eval-limit", type=int, default=90_000)
    parser.add_argument("--output", type=Path, default=RESULTS)
    args = parser.parse_args()
    if args.train_limit < 100 or args.eval_limit < 100:
        parser.error("limits must be at least 100")
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    usable, coverage = samples(args.train_limit, args.eval_limit)
    coverage.to_csv(output / "coverage.csv")
    test_a = usable[2017, "test"]
    test_b = usable[2018, "test"]
    drift = []
    for feature in FEATURES:
        a, b = test_a[feature], test_b[feature]
        drift.append(dict(feature=feature, median_2017=a.median(), median_2018=b.median(),
                          ks=float(ks_2samp(a, b, method="asymp").statistic)))
    pd.DataFrame(drift).sort_values("ks", ascending=False).to_csv(output / "feature_shift.csv", index=False)
    rows = []
    for source in (2017, 2018):
        validation = usable[source, "validation"]
        for seed in SEEDS:
            train = training_sample(usable[source, "train"], args.train_limit, seed)
            pair_labels = sorted(set(train["family"]) & set(test_a["family"]) & set(test_b["family"]))
            if BENIGN not in pair_labels or len(pair_labels) < 2:
                raise ValueError("Two or more common trained and tested families are required")
            for name in ("logistic", "forest"):
                for variant, columns in (("port", list(FEATURES)), ("no_port", CORE)):
                    model = (make_pipeline(QuantileTransformer(n_quantiles=128, random_state=seed),
                                           LogisticRegression(max_iter=800, class_weight="balanced",
                                                              random_state=seed))
                        if name == "logistic" else RandomForestClassifier(
                            n_estimators=48, max_depth=16, min_samples_leaf=4,
                            class_weight="balanced_subsample", random_state=seed, n_jobs=min(4, os.cpu_count() or 1)))
                    start = perf_counter()
                    tracemalloc.start()
                    with threadpool_limits(limits=4):
                        model.fit(train[columns], train["family"])
                    _, memory = tracemalloc.get_traced_memory()
                    tracemalloc.stop()
                    fit_seconds = perf_counter() - start
                    score, _ = scores(model, validation, columns)
                    cutoff = threshold(validation["family"].to_numpy(), score)
                    run = f"{source}-{seed}-{name}-{variant}"
                    artifact = output / f"{run}.joblib"
                    joblib.dump(dict(model=model, columns=columns, cutoff=cutoff), artifact, compress=3)
                    for target in (2017, 2018):
                        metrics = evaluate(usable[target, "test"], model, columns, cutoff, pair_labels, seed,
                                           output / f"{run}-to-{target}.parquet")
                        rows.append(dict(source=source, target=target, seed=seed, model=name, variant=variant,
                                         fit_seconds=fit_seconds, python_peak_bytes=memory,
                                         model_bytes=artifact.stat().st_size, train_rows=len(train),
                                         validation_rows=len(validation), cutoff=float(cutoff), **metrics))
                    (output / "metrics.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
                    print(f"{run}: finished both targets", flush=True)
        demo = usable[4035 - source, "test"]
        example = demo.groupby("family", group_keys=False).head(6)
        example[list(FEATURES) + ["family"]].to_csv(output / f"demo-from-{4035 - source}.csv", index=False)
    run_config = dict(seed_split=SPLIT_SEED, seeds=SEEDS, train_limit=args.train_limit,
                      eval_limit=args.eval_limit, cpu_workers=os.cpu_count(), platform=platform.platform(),
                      python=platform.python_version(), purpose="Offline CIC cross-dataset evaluation")
    (output / "config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
