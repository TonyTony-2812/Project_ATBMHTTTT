"""Recheck the downloaded data and all saved experiment outputs offline."""
import hashlib
import json
from collections import Counter
from itertools import groupby

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

from charts import check_matrix
from demo import predict
from download import ROOT
from prepare import CORE, FEATURES, LABEL_MAP, PREPARED, SHARDS, key
from train import BENIGN, RESULTS, samples


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_dataset():
    manifest = read_json(ROOT / "manifest.json")
    assert Counter(entry["year"] for entry in manifest.values()) == {2017: 1, 2018: 10}
    for name, entry in manifest.items():
        with (ROOT / name).open("rb") as handle:
            assert hashlib.file_digest(handle, "sha256").hexdigest() == entry["sha256"], name
            assert handle.tell() == entry["bytes"], name
    print("Verified SHA-256 and size of all 11 downloads", flush=True)
    audit = read_json(PREPARED / "quality.json")
    parquet = pq.ParquetFile(PREPARED / "flows.parquet")
    columns = list(FEATURES) + ["year", "hash", "shared", "family", "label"]
    counts = Counter()

    def chunks():
        for batch in parquet.iter_batches(batch_size=150_000, columns=columns):
            frame = batch.to_pandas()
            assert np.isfinite(frame[list(FEATURES)].to_numpy()).all()
            np.testing.assert_array_equal(pd.util.hash_pandas_object(frame[CORE], index=False), frame["hash"])
            names = {label: LABEL_MAP[key(label)] for label in frame["label"].unique()}
            assert frame["label"].map(names).eq(frame["family"]).all()
            yield frame[["year", "hash", "shared"]]

    # Row groups are written in hash-bucket order. A batch can straddle two buckets.
    partitions = (part for frame in chunks()
                  for _, part in frame.groupby(frame["hash"] % SHARDS, sort=False))
    for _, items in groupby(partitions, key=lambda part: int(part["hash"].iloc[0] % SHARDS)):
        bucket = pd.concat(items, ignore_index=True)
        a, b = (bucket.loc[bucket["year"].eq(year)] for year in (2017, 2018))
        assert a["hash"].is_unique and b["hash"].is_unique
        for current, other in ((a, b), (b, a)):
            np.testing.assert_array_equal(current["hash"].isin(other["hash"]), current["shared"])
        counts.update(bucket["year"].tolist())
    for year in (2017, 2018):
        raw = [row for row in audit["files"] if row["year"] == year]
        clean = [row for row in audit["dedup"] if row["year"] == year]
        assert counts[year] == sum(row["kept"] for row in clean)
        accepted = sum(row["rows"] - row["repeated_header"] - row["missing_or_nonfinite"] for row in raw)
        assert accepted == sum(row["kept"] + row["duplicate"] + row["conflict"] for row in clean)
    print(f"Verified features, labels, duplicates and overlap on {counts.total():,} prepared rows", flush=True)


def best_cutoff(truth, scores):
    def objective(cutoff):
        alert = scores >= cutoff
        tp = np.count_nonzero(alert & truth)
        fp = np.count_nonzero(alert & ~truth)
        fn = np.count_nonzero(~alert & truth)
        tn = len(truth) - tp - fp - fn
        return 2 * tp / (2 * tp + fp + fn) + 2 * tn / (2 * tn + fp + fn), cutoff
    return max(np.linspace(0.01, 0.99, 99), key=objective)


def verify_results():
    config = read_json(RESULTS / "config.json")
    records = read_json(RESULTS / "metrics.json")
    check_matrix(records)
    parts, coverage = samples(config["train_limit"], config["eval_limit"])
    pd.testing.assert_frame_equal(coverage.reset_index(), pd.read_csv(RESULTS / "coverage.csv"),
                                  check_dtype=False, check_categorical=False, check_index_type=False)
    for year in (2017, 2018):
        splits = [parts[year, name] for name in ("train", "validation", "test")]
        assert pd.concat(splits)["hash"].is_unique
        blocks = [set(zip(split["file"], split["block"])) for split in splits]
        assert sum(map(len, blocks)) == len(set.union(*blocks))
        assert not splits[-1]["shared"].any()
    assert not set(parts[2017, "test"]["hash"]) & set(parts[2018, "test"]["hash"])

    models = {}
    for row in records:
        source, target, seed = map(row.get, ("source", "target", "seed"))
        stem = f"{source}-{seed}-{row['model']}-{row['variant']}"
        path = RESULTS / f"{stem}.joblib"
        if stem not in models:
            artifact = joblib.load(path)
            model, columns, cutoff = map(artifact.get, ("model", "columns", "cutoff"))
            assert columns == (CORE if row["variant"] == "no_port" else list(FEATURES))
            validation = parts[source, "validation"]
            attack = model.classes_ != BENIGN
            probability = model.predict_proba(validation[columns])[:, attack].sum(axis=1).clip(0, 1)
            assert cutoff == best_cutoff(validation["family"].ne(BENIGN).to_numpy(), probability), stem
            models[stem] = (model, columns, cutoff)
        model, columns, cutoff = models[stem]
        assert row["cutoff"] == cutoff and row["model_bytes"] == path.stat().st_size
        test = parts[target, "test"].reset_index(drop=True)
        output = pd.read_parquet(RESULTS / f"{stem}-to-{target}.parquet")
        pd.testing.assert_frame_equal(output[["file", "block", "hash", "label", "family"]],
                                      test[["file", "block", "hash", "label", "family"]])
        attack = model.classes_ != BENIGN
        probability = model.predict_proba(test[columns])[:, attack]
        score = probability.sum(axis=1).clip(0, 1)
        pred = np.where(score >= cutoff, model.classes_[attack][probability.argmax(axis=1)], BENIGN)
        np.testing.assert_allclose(score, output["score"], rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(pred, output["prediction"])
        # Parallel forest sums can differ in the last bits and break exact-score ties for AUROC.
        score = output["score"].to_numpy()
        np.testing.assert_array_equal(confusion_matrix(test["family"], pred, labels=row["matrix_labels"]), row["matrix"])
        truth, alert = test["family"].ne(BENIGN).to_numpy(), pred != BENIGN
        common = test["family"].isin(row["labels"])
        ece = sum(abs((score[mask] - truth[mask]).sum()) for index in range(10)
                  if (mask := np.minimum(np.floor(score * 10), 9) == index).any()) / len(score)
        computed = [
            f1_score(test.loc[common, "family"], pred[common], labels=row["labels"], average="macro", zero_division=0),
            f1_score(truth, alert, average="macro"), alert[~truth].mean(), ece, roc_auc_score(truth, score),
        ]
        np.testing.assert_allclose(computed, [row[name] for name in
                                   ("macro_f1", "attack_macro_f1", "fpr", "ece", "auroc")], rtol=1e-12, atol=1e-12)
    print("Verified 24 validation thresholds and 48 sets of predictions and metrics", flush=True)

    raw = pd.DataFrame(records)
    keys = ["source", "target", "model", "variant"]
    run_keys = ["source", "seed", "model", "variant"]
    summary = pd.read_csv(RESULTS / "summary.csv").set_index(keys)
    gaps = pd.read_csv(RESULTS / "domain-gap.csv").set_index(run_keys)
    within = raw.loc[raw.source.eq(raw.target)].set_index(run_keys)
    cross = raw.loc[raw.source.ne(raw.target)].set_index(run_keys)
    for metric in ("macro_f1", "fpr", "ece", "attack_macro_f1", "auroc"):
        np.testing.assert_allclose(raw.groupby(keys)[metric].mean(), summary[f"{metric}_mean"])
        np.testing.assert_allclose(raw.groupby(keys)[metric].std(), summary[f"{metric}_std"])
        comparison = (cross[metric] - within[metric]).reindex(gaps.index)
        np.testing.assert_allclose(comparison, gaps[metric])
    figures = list((RESULTS / "figures").glob("*.png"))
    assert len(figures) == 7
    for item in figures:
        with Image.open(item) as figure:
            assert figure.format == "PNG"
            figure.verify()
    for year, name in [(2017, "demo-predictions.csv"), (2018, "demo-in-domain.csv")]:
        actual = predict(RESULTS / f"{year}-11-forest-no_port.joblib", RESULTS / "demo-from-2018.csv")
        pd.testing.assert_frame_equal(actual, pd.read_csv(RESULTS / name))
    print("Verified summaries, 7 PNGs and both offline demos")


if __name__ == "__main__":
    verify_dataset()
    verify_results()
