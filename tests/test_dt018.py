import io
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from itertools import product
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

import download
import train
from charts import check_matrix
from demo import predict
from prepare import FEATURES, aligned_columns, deduplicate, partition
from train import SEEDS, calibration, estimate_interval, split_groups, threshold


class DT018Tests(unittest.TestCase):
    def test_csv_cleaning_and_validation(self):
        headers = [names[0] for names in FEATURES.values()] + [" Label"]
        content = [",".join(headers), ",".join(["1"] * len(FEATURES) + ["Web Attack â€“ XSS"]),
                   ",".join(["Infinity"] * len(FEATURES) + ["BENIGN"]), ",".join(headers)]
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            audit = []
            partition(io.BytesIO("\n".join(content).encode("latin1", errors="replace")),
                      "sample.csv", 2017, 0, folder, audit)
            data = pd.read_parquet(next(folder.glob("*.parquet")))
            self.assertEqual(data.family.tolist(), ["Web"])
            self.assertEqual(audit[0]["missing_or_nonfinite"], 1)
            self.assertEqual(audit[0]["repeated_header"], 1)
            with self.assertRaisesRegex(ValueError, "missing columns"):
                partition(io.BytesIO(b"Label\nBENIGN"), "bad.csv", 2017, 0, folder, [])

    def test_dedup_ignores_ports_and_discards_conflicts(self):
        data = pd.DataFrame(dict(hash=[1, 1, 2, 2], family=["Bot", "Bot", "Bot", "Benign"], port=[0, 9, 8, 1]))
        clean, conflict, duplicate = deduplicate(data)
        self.assertEqual(clean.hash.tolist(), [1])
        self.assertEqual((conflict, duplicate), (2, 1))

    def test_split_keeps_blocks_together(self):
        data = pd.DataFrame(dict(year=[2017] * 100, file=[0] * 100, block=np.repeat(np.arange(50), 2)))
        data["split"] = split_groups(data)
        self.assertEqual(data.groupby("block")["split"].nunique().max(), 1)
        self.assertEqual(data.split.nunique(), 3)

    def test_threshold_and_calibration(self):
        truth = np.array([False, False, True, True])
        score = np.array([0., .3, .7, 1.])
        chosen = threshold(np.where(truth, "Bot", "Benign"), score)
        self.assertEqual(f1_score(truth, score >= chosen, average="macro"), 1)
        error, bins = calibration(truth, score)
        self.assertAlmostEqual(error, .15)
        self.assertEqual(sum(item[1] for item in bins), 4)

    def test_interval_counts_other_as_miss(self):
        data = pd.DataFrame(dict(file=[0, 0], block=[1, 1], family=["Bot", "Benign"],
                                 prediction=["Web", "Benign"]))
        self.assertEqual(estimate_interval(data, ["Benign", "Bot"], 11), [.5, .5])

    def test_demo_integration_and_invalid_input(self):
        frame = pd.DataFrame({"duration": [0, 1, 8, 9], "family": ["Benign", "Benign", "Bot", "Bot"]})
        model = LogisticRegression(solver="newton-cholesky").fit(frame[["duration"]], frame["family"])
        with tempfile.TemporaryDirectory() as directory:
            artifact = Path(directory) / "model.joblib"
            sample = Path(directory) / "sample.csv"
            joblib.dump(dict(model=model, columns=["duration"], cutoff=.5), artifact)
            frame.to_csv(sample, index=False)
            self.assertTrue(predict(artifact, sample).correct.all())
            frame[["family"]].to_csv(sample, index=False)
            with self.assertRaisesRegex(ValueError, "Missing input"):
                predict(artifact, sample)

    def test_demo_rejects_bad_csv_and_model(self):
        model = LogisticRegression(solver="newton-cholesky").fit(
            pd.DataFrame({"duration": [0, 1, 8, 9]}), ["Benign", "Benign", "Bot", "Bot"])
        with tempfile.TemporaryDirectory() as directory:
            artifact = Path(directory) / "model.joblib"
            sample = Path(directory) / "sample.csv"
            valid = dict(model=model, columns=["duration"], cutoff=.5)
            joblib.dump(valid, artifact)
            cases = [
                ("", "unique headers"), ("duration\n", "at least one row"),
                ("duration,duration\n1,2\n", "unique headers"),
                ("duration,\n1,2\n", "unique headers"),
                ("duration,family\n99,1,Bot\n", "wrong number of fields"),
                ("duration,family\n123\n", "wrong number of fields"),
                ('duration\n"123\n', "Cannot read input CSV"),
                ("duration\nNaN\n", "finite numeric"),
                ("duration\nInfinity\n", "finite numeric"),
                ("duration\ninvalid\n", "finite numeric"),
                ("duration\n1e100\n", "float32 range"),
            ]
            for content, error in cases:
                with self.subTest(content=content), self.assertRaisesRegex(ValueError, error):
                    sample.write_text(content, encoding="utf-8")
                    predict(artifact, sample)
            sample.write_bytes(b"duration\n\xff\n")
            with self.assertRaisesRegex(ValueError, "Cannot read input CSV"):
                predict(artifact, sample)
            sample.write_text('family,duration\n"Benign",1\n', encoding="utf-8-sig")
            self.assertTrue(predict(artifact, sample).correct.all())
            demo_script = Path(__file__).resolve().parents[1] / "demo.py"
            command = [sys.executable, str(demo_script), str(artifact), str(sample)]
            for output in (sample, artifact):
                with self.subTest(output=output):
                    before = output.read_bytes()
                    result = subprocess.run([*command, "--output", str(output)], capture_output=True)
                    self.assertEqual(result.returncode, 2)
                    self.assertIn(b"Output must be different", result.stderr)
                    self.assertEqual(output.read_bytes(), before)
            for bad in ({}, valid | {"cutoff": float("nan")}, valid | {"columns": ["duration"] * 2}):
                joblib.dump(bad, artifact)
                with self.assertRaisesRegex(ValueError, "Invalid model artifact"):
                    predict(artifact, sample)
            artifact.write_bytes(b"not a model")
            with self.assertRaisesRegex(ValueError, "Cannot read trusted model"):
                predict(artifact, sample)

    def test_duplicate_required_columns_and_unknown_label(self):
        headers = [names[1] for names in FEATURES.values()] + ["Label"]
        for duplicate in ("Label.1", " Flow Duration "):
            with self.subTest(duplicate=duplicate), self.assertRaisesRegex(ValueError, "ambiguous columns"):
                aligned_columns(headers + [duplicate], 2018)
        with self.assertRaisesRegex(ValueError, "Unsupported dataset year"):
            aligned_columns(headers, 2019)
        content = ",".join(headers) + "\n" + ",".join(["1"] * len(FEATURES) + ["New attack family"])
        with tempfile.TemporaryDirectory() as directory, self.assertRaisesRegex(ValueError, "unexpected labels"):
            partition(io.BytesIO(content.encode()), "bad.csv", 2018, 0, Path(directory), [])

    def test_missing_training_data_has_actionable_error(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            frame = pd.DataFrame(dict(year=[2017], file=[0], block=[0], family=["Benign"], shared=[False]))
            frame.to_parquet(root / "flows.parquet", index=False)
            with patch.object(train, "PREPARED", root), self.assertRaisesRegex(
                    ValueError, r"2017 train (has no rows|requires both benign and attack rows)"):
                train.samples(100, 100)

    def test_cutoff_matches_independent_formula(self):
        rng = np.random.default_rng(123)
        grid = np.linspace(0.01, 0.99, 99)
        for _ in range(12):
            truth = rng.random(50) > .8
            score = rng.choice(grid, 50)
            chosen = threshold(np.where(truth, "Bot", "Benign"), score)
            optimal = max(grid, key=lambda t: (f1_score(truth, score >= t, average="macro", zero_division=0), t))
            self.assertAlmostEqual(chosen, optimal)

    def test_run_matrix_rejects_partial_and_duplicate_records(self):
        keys = ("source", "target", "seed", "model", "variant")
        records = [dict(zip(keys, values)) for values in
                   product((2017, 2018), (2017, 2018), SEEDS, ("forest", "logistic"), ("port", "no_port"))]
        check_matrix(records)
        for invalid in (records[:-1], records[:-1] + records[:1], records[:-1] + [{}]):
            with self.assertRaisesRegex(ValueError, "every year, seed"):
                check_matrix(invalid)

    def test_download_rejects_corruption_without_replacing_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / "raw"
            path = raw / "2018" / "flows.csv"
            path.parent.mkdir(parents=True)
            path.write_bytes(b"abce")
            name = path.relative_to(root).as_posix()
            item = (2018, "https://example.invalid/flows.csv", path.name, 4, "release", None)
            expected = hashlib.sha256(b"abcd").hexdigest()
            manifest = root / "manifest.json"
            saved = {name: dict(url=item[1], source_last_modified=item[4], sha256=expected)}
            manifest.write_text(json.dumps(saved), encoding="utf-8")
            fake_disk = type("Disk", (), {"free": 10 * 1024**3})()
            with patch.object(download, "ROOT", root), patch.object(download, "RAW", raw), \
                    patch.object(download, "inventory_2018", return_value=[item]), \
                    patch.object(download.shutil, "disk_usage", return_value=fake_disk), \
                    patch.object(sys, "argv", ["download.py", "--year", "2018"]), \
                    self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                download.main()
            self.assertEqual(json.loads(manifest.read_text()), saved)
            self.assertEqual(path.read_bytes(), b"abce")
            changed = (*item[:4], "different release", None)
            with patch.object(download, "ROOT", root), patch.object(download, "RAW", raw), \
                    patch.object(download, "inventory_2018", return_value=[changed]), \
                    patch.object(download.shutil, "disk_usage", return_value=fake_disk), \
                    patch.object(sys, "argv", ["download.py", "--year", "2018"]), \
                    self.assertRaisesRegex(ValueError, "Source changed"):
                download.main()
            self.assertEqual(json.loads(manifest.read_text()), saved)

    def test_download_never_promotes_truncated_zip(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / "raw"
            path = raw / "2017" / "data.zip"
            path.parent.mkdir(parents=True)
            partial = path.with_suffix(".zip.part")
            partial.write_bytes(b"PK\x03\x04truncated")
            item = (2017, "https://example.invalid/data.zip", path.name, partial.stat().st_size, None, None)
            with patch.object(download, "ROOT", root), patch.object(download, "RAW", raw):
                with self.assertRaisesRegex(ValueError, "complete ZIP archive"):
                    download.fetch(item)
                self.assertFalse(path.exists())
                with ZipFile(partial, "w") as archive:
                    archive.writestr("flows.csv", "a,b\n1,2\n")
                metadata = download.fetch((*item[:3], partial.stat().st_size, *item[4:]))
                self.assertEqual(metadata["bytes"], path.stat().st_size)
                self.assertFalse(partial.exists())

    def test_download_range_retries_incomplete_payload(self):
        class Response(io.BytesIO):
            headers = {"Content-Range": "bytes 0-3/4"}

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "flows.csv.part"
            with patch.object(download, "urlopen", side_effect=[Response(b"ab"), Response(b"abcd")]) as mock:
                download.fetch_ranges("https://example.invalid/flows.csv", path, 4)
            self.assertEqual(path.read_bytes(), b"abcd")
            self.assertEqual(mock.call_count, 2)

    def test_download_range_refuses_wrong_content_range(self):
        class Response(io.BytesIO):
            headers = {"Content-Range": "bytes 1-4/4"}

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "flows.csv.part"
            with patch.object(download, "urlopen", side_effect=[Response(b"x" * 4) for _ in range(3)]) as mock:
                with self.assertRaisesRegex(OSError, "Unexpected HTTP range"):
                    download.fetch_ranges("https://example.invalid/flows.csv", path, 4)
            self.assertFalse(path.exists())
            self.assertEqual(mock.call_count, 3)


if __name__ == "__main__":
    unittest.main()
