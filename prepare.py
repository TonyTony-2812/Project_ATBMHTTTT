"""Align published CICFlowMeter CSVs and deduplicate feature vectors."""
import argparse
import json
import re
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from download import RAW, ROOT

FEATURES = {
    "dst_port": ("Destination Port", "Dst Port"),
    "duration": ("Flow Duration", "Flow Duration"),
    "fwd_packets": ("Total Fwd Packets", "Tot Fwd Pkts"),
    "bwd_packets": ("Total Backward Packets", "Tot Bwd Pkts"),
    "fwd_bytes": ("Total Length of Fwd Packets", "TotLen Fwd Pkts"),
    "bwd_bytes": ("Total Length of Bwd Packets", "TotLen Bwd Pkts"),
    "fwd_max": ("Fwd Packet Length Max", "Fwd Pkt Len Max"),
    "fwd_mean": ("Fwd Packet Length Mean", "Fwd Pkt Len Mean"),
    "bwd_max": ("Bwd Packet Length Max", "Bwd Pkt Len Max"),
    "bwd_mean": ("Bwd Packet Length Mean", "Bwd Pkt Len Mean"),
    "iat_mean": ("Flow IAT Mean", "Flow IAT Mean"),
    "iat_std": ("Flow IAT Std", "Flow IAT Std"),
    "iat_max": ("Flow IAT Max", "Flow IAT Max"),
    "pkt_mean": ("Packet Length Mean", "Pkt Len Mean"),
    "pkt_std": ("Packet Length Std", "Pkt Len Std"),
    "syn_count": ("SYN Flag Count", "SYN Flag Cnt"),
    "ack_count": ("ACK Flag Count", "ACK Flag Cnt"),
}
CORE = list(FEATURES)[1:]
FAMILIES = {
    "Benign": ("benign",),
    "Brute force": ("ftppatator", "sshpatator", "ftpbruteforce", "sshbruteforce"),
    "DoS": ("doshulk", "dosgoldeneye", "dosslowloris", "dosslowhttptest",
            "dosattackshulk", "dosattacksgoldeneye", "dosattacksslowloris", "dosattacksslowhttptest"),
    "DDoS": ("ddos", "ddosattackloicudp", "ddosattacksloicudp", "ddosattackhoic",
             "ddosattackshoic", "ddosattackloichttp", "ddosattacksloichttp"),
    "Web": ("webattackbruteforce", "webattackxss", "webattacksqlinjection",
            "bruteforceweb", "bruteforcexss", "sqlinjection"),
    "Infiltration": ("infiltration", "infilteration"),
    "Bot": ("bot", "botnet"),
    "Port scan": ("portscan",),
    "Heartbleed": ("heartbleed",),
}
LABEL_MAP = {label: family for family, labels in FAMILIES.items() for label in labels}
PREPARED = ROOT / "prepared"
SHARDS = 32
BLOCK = 4096


def key(value):
    return re.sub("[^a-z0-9]", "", value.lower())


def aligned_columns(headers, year):
    if year not in (2017, 2018):
        raise ValueError(f"Unsupported dataset year: {year}")
    candidates = {}
    for header in headers:
        # pandas appends numeric suffixes to exact duplicate header names.
        candidates.setdefault(key(re.sub(r"\.\d+$", "", header.strip())), []).append(header)
    required = {key(aliases[year - 2017]): name for name, aliases in FEATURES.items()}
    required["label"] = "label"
    missing = required.keys() - candidates.keys()
    if missing:
        raise ValueError(f"{year} missing columns: {sorted(missing)}")
    ambiguous = [name for name in required if len(candidates[name]) != 1]
    if ambiguous:
        raise ValueError(f"{year} ambiguous columns: {sorted(ambiguous)}")
    return {candidates[item][0]: name for item, name in required.items()}


def partition(csv, name, year, file_id, staging, audit):
    options = dict(encoding="latin1")
    columns = aligned_columns(pd.read_csv(csv, nrows=0, **options).columns, year)
    csv.seek(0)
    counts = Counter()
    original_labels = Counter()
    offset = 0
    for frame in pd.read_csv(csv, usecols=list(columns), dtype=str, chunksize=150_000, **options):
        n = len(frame)
        frame = frame.rename(columns=columns)
        labels = frame.pop("label").fillna("").str.strip()
        normalized = labels.map({label: key(label) for label in labels.unique()})
        repeated_header = normalized.eq("label")
        families = normalized.map(LABEL_MAP)
        unknown = families.isna() & ~repeated_header
        if unknown.any():
            raise ValueError(f"{name}: unexpected labels {labels[unknown].unique().tolist()}")
        numeric = frame[list(FEATURES)].apply(pd.to_numeric, errors="coerce").astype("float32")
        numeric = numeric.replace([np.inf, -np.inf], np.nan)
        missing = numeric.isna().any(axis=1)
        # Canonicalize signed zero before hashing model inputs.
        numeric[numeric == 0] = 0
        valid = ~repeated_header & ~missing
        counts.update(rows=n, repeated_header=int(repeated_header.sum()),
                      missing_or_nonfinite=int((missing & ~repeated_header).sum()))
        original_labels.update(labels[~repeated_header])
        numeric["family"] = families
        numeric["label"] = labels
        numeric["file"] = np.uint8(file_id)
        numeric["block"] = ((np.arange(n) + offset) // BLOCK).astype("uint32")
        numeric = numeric[valid].copy()
        numeric["hash"] = pd.util.hash_pandas_object(numeric[CORE], index=False)
        for bucket, rows in numeric.groupby(numeric["hash"] % SHARDS):
            rows.to_parquet(staging / f"{bucket:02}-{year}-{file_id:02}-{offset:09}.parquet", index=False)
        offset += n
    audit.append(dict(year=year, file=name, file_id=file_id, **counts, original_labels=original_labels))
    print(f"{year} {name}: {offset:,} rows", flush=True)


def deduplicate(frame):
    conflict = frame.groupby("hash")["family"].transform("nunique").gt(1)
    clean = frame.loc[~conflict].drop_duplicates("hash").copy()
    return clean, int(conflict.sum()), int((~conflict).sum() - len(clean))


def assemble(staging):
    audit = []
    path = PREPARED / "flows.parquet"
    pending = path.with_suffix(".tmp")
    writer = None
    try:
        for bucket in range(SHARDS):
            parts = {}
            for year in (2017, 2018):
                files = sorted(staging.glob(f"{bucket:02}-{year}-*.parquet"))
                if not files:
                    continue
                frame = pd.concat(map(pd.read_parquet, files), ignore_index=True)
                clean, conflict, duplicate = deduplicate(frame)
                clean["year"] = np.int16(year)
                parts[year] = clean
                audit.append(dict(bucket=bucket, year=year, duplicate=duplicate,
                                  conflict=conflict, kept=len(clean)))
            for year, frame in parts.items():
                other = parts.get(4035 - year)
                frame["shared"] = frame["hash"].isin(other["hash"]) if other is not None else False
                table = pa.Table.from_pandas(frame, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(pending, table.schema, compression="zstd")
                writer.write_table(table)
            print(f"Deduplicated {bucket + 1}/{SHARDS} partitions", flush=True)
    finally:
        if writer:
            writer.close()
    if not writer:
        raise ValueError("No prepared rows")
    pending.replace(path)
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait-2018", type=int, default=0, metavar="SECONDS")
    args = parser.parse_args()
    PREPARED.mkdir(parents=True, exist_ok=True)
    audit = []
    with TemporaryDirectory(dir=ROOT) as directory:
        staging = Path(directory)
        with ZipFile(RAW / "2017" / "MachineLearningCSV.zip") as archive:
            entries = sorted(n for n in archive.namelist() if n.lower().endswith(".csv") and "__MACOSX" not in n)
            if len(entries) != 8:
                raise ValueError("Expected 8 CIC2017 CSV files")
            for index, name in enumerate(entries):
                with archive.open(name) as csv:
                    partition(csv, Path(name).name, 2017, index, staging, audit)
        deadline = monotonic() + args.wait_2018
        paths = sorted((RAW / "2018").glob("*.csv"))
        while len(paths) < 10 and monotonic() < deadline:
            sleep(5)
            paths = sorted((RAW / "2018").glob("*.csv"))
        if len(paths) != 10:
            raise ValueError(f"Expected 10 CIC2018 CSV files, found {len(paths)}")
        for index, path in enumerate(paths):
            with path.open("rb") as csv:
                partition(csv, path.name, 2018, index, staging, audit)
        dedup = assemble(staging)
    (PREPARED / "quality.json").write_text(json.dumps(dict(files=audit, dedup=dedup), indent=2), encoding="utf-8")
    (PREPARED / "schema.json").write_text(json.dumps(dict(features=FEATURES, labels=FAMILIES), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
