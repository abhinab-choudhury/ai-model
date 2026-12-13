"""Download the datasets named in Anand et al. (2023) into one unified CSV.

Sources used (verified reachable, no login needed):
  * OLID (English, Twitter)      - HuggingFace mirror 'christophsonntag/OLID'
                                   (train.csv 2.8 MB / test.csv, label = subtask_a)
  * HASOC basic train mirror     - HuggingFace 'nikitadesai/hasoc'
                                   (columns: rawtweets / binary class HOF|NOT)
Official HASOC 2020 EN/HI/DE files and CAALDYC are not openly downloadable;
drop those CSVs into data/raw/manual/ (any HASOC/OLID-style columns) and
they are picked up automatically with language taken from the file name,
e.g. hasoc_en.csv, hasoc_hi.csv, hasoc_de.csv (or a 'language' column).

Output: data/processed/all.csv  with columns  text,label,language,source
Run:    python -m src.download_data [--force]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.preprocess import deduplicate, load_csv_flexible  # noqa: E402

HF = "https://huggingface.co/datasets"
SOURCES = {
    "olid_train": (f"{HF}/christophsonntag/OLID/resolve/main/train.csv", "en", "OLID"),
    "olid_test": (f"{HF}/christophsonntag/OLID/resolve/main/test.csv", "en", "OLID"),
    "hasoc_basic": (f"{HF}/nikitadesai/hasoc/resolve/main/traindata-basic.csv", "auto", "HASOC-mirror"),
}

BASE = Path(__file__).resolve().parent.parent
RAW = BASE / "data" / "raw"
PROCESSED = BASE / "data" / "processed" / "all.csv"


def download(url: str, dest: Path, force: bool) -> bool:
    if dest.exists() and dest.stat().st_size > 1000 and not force:
        print(f"  exists: {dest.name}")
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        import requests
        with requests.get(url, stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(dest, "wb") as f:
                for chunk in r.iter_content(1 << 16):
                    f.write(chunk)
        print(f"  downloaded: {dest.name} ({dest.stat().st_size/1e6:.1f} MB)")
        return True
    except Exception as e:  # noqa: BLE001
        print(f"  FAILED {url}\n    {e}")
        return False


def manual_files() -> list[tuple[Path, str]]:
    out = []
    d = RAW / "manual"
    if d.is_dir():
        for p in sorted(d.glob("*.csv")):
            lang = next((l for l in ("_en", "_hi", "_de") if l in p.stem.lower()),
                        "auto")
            out.append((p, lang.strip("_")))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="re-download even if present")
    args = ap.parse_args()

    rows: list[dict] = []
    print("[1/3] Downloading OLID + HASOC mirror ...")
    for name, (url, lang, source) in SOURCES.items():
        dest = RAW / f"{name}.csv"
        if download(url, dest, args.force):
            got = load_csv_flexible(dest, lang, source)
            print(f"  {name}: {len(got)} usable rows")
            rows += got

    print("[2/3] Checking data/raw/manual/ for official HASOC/CAALDYC files ...")
    for p, lang in manual_files():
        got = load_csv_flexible(p, lang, p.stem)
        print(f"  {p.name}: {len(got)} usable rows (language={lang})")
        rows += got
    if not manual_files():
        print("  (none found — see README 'Getting the official HASOC files')")

    rows = deduplicate(rows)
    print(f"[3/3] Writing {PROCESSED} : {len(rows)} rows")
    PROCESSED.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows, columns=["text", "label", "language", "source"])
    df.to_csv(PROCESSED, index=False)
    print(df.groupby(["language", "label"]).size().to_string())
    print("\nNext: python -m src.train")


if __name__ == "__main__":
    main()
