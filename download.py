"""Fetch the public labeled flow exports and record their provenance."""
import argparse
import hashlib
import json
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen
from xml.etree import ElementTree
from zipfile import BadZipFile, ZipFile

ROOT = Path(__file__).resolve().parent / "dataset"
RAW = ROOT / "raw"
AWS = "https://cse-cic-ids2018.s3.ca-central-1.amazonaws.com"
PREFIX = "Processed Traffic Data for ML Algorithms/"
SOURCES = {
    2017: "https://www.unb.ca/cic/datasets/ids-2017.html",
    2018: "https://www.unb.ca/cic/datasets/ids-2018.html",
}


def inventory_2018():
    with urlopen(f"{AWS}/?list-type=2&prefix={quote(PREFIX)}", timeout=30) as response:
        listing = ElementTree.parse(response)
    files = []
    for entry in listing.findall(".//{*}Contents"):
        key = entry.findtext("{*}Key")
        if key.endswith(".csv"):
            files.append((2018, f"{AWS}/{quote(key)}", Path(key).name,
                          int(entry.findtext("{*}Size")), entry.findtext("{*}LastModified"), None))
    if len(files) != 10:
        raise ValueError(f"Expected 10 official 2018 CSV objects, got {len(files)}")
    return files


def fetch_ranges(url, partial, size):
    part_size = 64 * 1024**2

    def fetch_range(start):
        end = min(start + part_size, size) - 1
        chunk = partial.with_suffix(f".range-{start}")
        if chunk.exists() and chunk.stat().st_size == end - start + 1:
            return chunk
        request = Request(url, headers={"Range": f"bytes={start}-{end}"})
        for attempt in range(3):
            try:
                with urlopen(request, timeout=45) as response:
                    if response.headers.get("Content-Range") != f"bytes {start}-{end}/{size}":
                        raise OSError(f"Unexpected HTTP range for {start}-{end}")
                    with chunk.open("wb") as handle:
                        shutil.copyfileobj(response, handle, length=1024**2)
                if chunk.stat().st_size != end - start + 1:
                    raise OSError(f"Incomplete HTTP range for {start}-{end}")
                print(f"  {partial.stem}: fetched range {start // part_size + 1}/{(size - 1) // part_size + 1}",
                      flush=True)
                return chunk
            except OSError:
                if attempt == 2:
                    raise

    with ThreadPoolExecutor(max_workers=6) as pool:
        chunks = list(pool.map(fetch_range, range(0, size, part_size)))
    with partial.open("wb") as handle:
        for chunk in chunks:
            with chunk.open("rb") as source:
                shutil.copyfileobj(source, handle, length=1024**2)
            chunk.unlink()


def fetch(item):
    year, url, name, size, release, expected_hash = item
    directory = RAW / str(year)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / name
    partial = target.with_suffix(target.suffix + ".part")
    if not target.exists():
        if size is not None and partial.exists() and partial.stat().st_size > size:
            raise ValueError(f"Oversized partial file: {partial}")
        if size is None or not partial.exists() or partial.stat().st_size != size:
            if size is not None and size > 512 * 1024**2:
                fetch_ranges(url, partial, size)
            else:
                subprocess.run(["curl.exe", "--fail", "--location", "--retry", "3",
                                "--silent", "--show-error", "--continue-at", "-",
                                "--output", str(partial), url], check=True)
    candidate = target if target.exists() else partial
    if size is not None and candidate.stat().st_size != size:
        raise ValueError(f"Unexpected file size: {candidate}")
    with candidate.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if expected_hash and digest != expected_hash:
        raise ValueError(f"SHA-256 mismatch: {candidate}")
    if year == 2017:
        try:
            with ZipFile(candidate) as archive:
                if not any(name.lower().endswith(".csv") for name in archive.namelist()):
                    raise ValueError(f"ZIP archive contains no CSV files: {candidate}")
        except BadZipFile as exc:
            raise ValueError(f"Expected a complete ZIP archive: {candidate}") from exc
    if candidate == partial:
        partial.replace(target)
    return dict(year=year, path=target.relative_to(ROOT).as_posix(), url=url,
                source=SOURCES[year], source_last_modified=release, bytes=target.stat().st_size,
                sha256=digest, verified_utc=datetime.now(timezone.utc).isoformat(),
                terms="Cite original CIC dataset; see publisher source for terms.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", choices=["2017", "2018", "both"], default="both")
    parser.add_argument("--url-2017")
    parser.add_argument("--sha256-2017")
    parser.add_argument("--bytes-2017", type=int)
    args = parser.parse_args()
    files = inventory_2018() if args.year != "2017" else []
    if args.year != "2018":
        if not args.url_2017:
            parser.error("Supply the publisher ZIP URL with --url-2017 (or documented mirror).")
        files.insert(0, (2017, args.url_2017, "MachineLearningCSV.zip",
                         args.bytes_2017, None, args.sha256_2017))
    needed = sum(i[3] or 0 for i in files if not (RAW / str(i[0]) / i[2]).exists())
    if shutil.disk_usage(ROOT.parent).free < needed + 4 * 1024**3:
        raise OSError("Insufficient disk space for downloads and prepared data.")
    manifest = ROOT / "manifest.json"
    entries = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {}
    for item in files:
        print(f"Checking {item[0]} {item[2]}", flush=True)
        target = RAW / str(item[0]) / item[2]
        path = target.relative_to(ROOT).as_posix()
        previous = entries.get(path)
        same_source = previous and previous["url"] == item[1] and previous["source_last_modified"] == item[4]
        if previous and target.exists() and not same_source:
            raise ValueError(f"Source changed for {target}. Move the old file aside before downloading again.")
        if same_source:
            # Reuse a recorded digest so a local bit flip cannot silently update the manifest.
            item = (*item[:-1], item[-1] or previous["sha256"])
        entry = fetch(item)
        if previous and previous["sha256"] == entry["sha256"]:
            entry["first_recorded_utc"] = previous.get("first_recorded_utc", previous["verified_utc"])
        else:
            entry["first_recorded_utc"] = entry["verified_utc"]
        entries[entry["path"]] = entry
        pending = manifest.with_suffix(".tmp")
        pending.write_text(json.dumps(entries, indent=2), encoding="utf-8")
        pending.replace(manifest)


if __name__ == "__main__":
    main()
