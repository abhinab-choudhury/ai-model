"""Download the datasets named in Anand et al. (2023) into one unified CSV.

Sources used (verified reachable, no login needed) — paper languages EN/HI/DE/ES/BN:
  * OLID (English, Twitter)      - HuggingFace mirror 'christophsonntag/OLID'
                                   (train.csv 2.8 MB / test.csv, label = subtask_a)
  * HASOC basic train mirror     - HuggingFace 'nikitadesai/hasoc'
                                   (columns: rawtweets / binary class HOF|NOT)
  * GermEval 2018 (German)       - official GitHub uds-lsv/GermEval-2018-Data
                                   (headerless TSV: text, OTHER|OFFENSE, fine label).
                                   Substitutes HASOC-DE, which is not openly downloadable.
  * Bengali hate speech (BN)     - HuggingFace 'Yanjo/bengali-hate-speech-dataset'
                                   (30,000 rows: sentence, hate 0/1, category)
  * HatEval Spanish dev (ES)     - GitHub finiteautomata/hatEval
                                   (1,000 rows: text, HS 0.0/1.0). If HF_TOKEN is set
                                   in the environment, the larger gated Spanish
                                   superset (manueltonneau) is tried first instead.
Official HASOC 2020 EN/HI/DE files and CAALDYC are not openly downloadable;
drop those CSVs into data/raw/manual/ (any HASOC/OLID-style columns) and
they are picked up automatically with language taken from the file name,
e.g. hasoc_en.csv, hasoc_hi.csv, hasoc_de.csv (or a 'language' column).

Output: data/processed/all.csv  with columns  text,label,language,source
Run:    python -m src.download_data [--force]
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.preprocess import clean_text, deduplicate, load_csv_flexible, normalize_label  # noqa: E402

HF = "https://huggingface.co/datasets"
SOURCES = {
    "olid_train": (f"{HF}/christophsonntag/OLID/resolve/main/train.csv", "en", "OLID"),
    "olid_test": (f"{HF}/christophsonntag/OLID/resolve/main/test.csv", "en", "OLID"),
    "hasoc_basic": (f"{HF}/nikitadesai/hasoc/resolve/main/traindata-basic.csv", "auto", "HASOC-mirror"),
    "bengali_hate": (f"{HF}/Yanjo/bengali-hate-speech-dataset/resolve/main/Bengali%20hate%20speech.csv", "bn", "BengaliHateSpeech"),
}

# GermEval 2018 (German offensive language, official release): headerless TSV
GERMEVAL = {
    "germeval_train": "https://raw.githubusercontent.com/uds-lsv/GermEval-2018-Data/master/germeval2018.training.txt",
    "germeval_test": "https://raw.githubusercontent.com/uds-lsv/GermEval-2018-Data/master/germeval2018.test.txt",
}
# Spanish: gated superset (needs HF_TOKEN with access granted) or HatEval-ES dev fallback
ES_SUPERSET_URL = f"{HF}/manueltonneau/spanish-hate-speech-superset/resolve/main/es_hf_102024.csv"
ES_DEV_URL = ("https://raw.githubusercontent.com/finiteautomata/hatEval/master/"
              "notebooks/es/error_analysis/dev_with_annotations.es.csv")


def load_germeval_txt(path: Path) -> list[dict]:
    """GermEval TSV rows: text <TAB> OTHER|OFFENSE <TAB> fine-label."""
    rows = []
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            label = normalize_label(parts[1])
            if label is None or not parts[0].strip():
                continue
            rows.append({"text": clean_text(parts[0]), "label": label,
                         "language": "de", "source": "GermEval2018"})
    return rows

BASE = Path(__file__).resolve().parent.parent
RAW = BASE / "data" / "raw"
PROCESSED = BASE / "data" / "processed" / "all.csv"


def download(url: str, dest: Path, force: bool, headers: dict | None = None) -> bool:
    if dest.exists() and dest.stat().st_size > 1000 and not force:
        print(f"  exists: {dest.name}")
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        import requests
        with requests.get(url, stream=True, timeout=120, headers=headers or {}) as r:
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
            lang = next((l for l in ("_bn", "_es", "_en", "_hi", "_de") if l in p.stem.lower()),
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

    print("[1b/3] Downloading GermEval 2018 (German) + Spanish (ES) ...")
    for name, url in GERMEVAL.items():
        dest = RAW / f"{name}.txt"
        if download(url, dest, args.force):
            got = load_germeval_txt(dest)
            print(f"  {name}: {len(got)} usable rows")
            rows += got

    token = os.environ.get("HF_TOKEN", "").strip()
    es_dest = RAW / "spanish_superset.csv"
    if token and download(ES_SUPERSET_URL, es_dest, args.force,
                          headers={"Authorization": f"Bearer {token}"}):
        got = load_csv_flexible(es_dest, "es", "SpanishSuperset")
        print(f"  spanish_superset (HF_TOKEN): {len(got)} usable rows")
        rows += got
    else:
        if token:
            print("  Spanish superset download failed/invalid — falling back to HatEval-ES dev")
        es_dev = RAW / "hateval_es_dev.csv"
        if download(ES_DEV_URL, es_dev, args.force):
            got = load_csv_flexible(es_dev, "es", "HatEval-ES-dev")
            print(f"  hateval_es_dev: {len(got)} usable rows")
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
