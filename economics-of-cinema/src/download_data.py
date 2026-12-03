"""
download_data.py: fetch the raw data into data/raw/ (git-ignored).

  The Numbers budgets  classdata R package by Heike Hofmann (CC BY 4.0), from GitHub
  TMDB movies          Kaggle "Full TMDB Movies Dataset" (asaniczka), via the Kaggle API

The Kaggle download needs credentials: set KAGGLE_USERNAME and KAGGLE_KEY as
environment variables (in GitHub Actions they come from repository secrets), or put
kaggle.json in ~/.kaggle/. Files that already exist are not downloaded again.

Usage:  python src/download_data.py [--force]
"""
from __future__ import annotations

import argparse
import tempfile
import urllib.request
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
NUMBERS_URL = "https://raw.githubusercontent.com/heike/classdata/master/data/budget.rda"
NUMBERS_CSV = RAW / "the_numbers_budgets.csv"
TMDB_DATASET = "asaniczka/tmdb-movies-dataset-2023-930k-movies"
TMDB_CSV = RAW / "TMDB_movie_dataset_v11.csv"


def get_numbers() -> None:
    import pyreadr  # reads R data files without R

    with tempfile.TemporaryDirectory() as tmp:
        rda = Path(tmp) / "budget.rda"
        urllib.request.urlretrieve(NUMBERS_URL, rda)
        df = pyreadr.read_r(str(rda))["budget"]
    df.columns = ["release_date", "movie", "production_budget", "domestic_gross", "worldwide_gross"]
    df.to_csv(NUMBERS_CSV, index=False)
    print(f"The Numbers: {len(df):,} films -> {NUMBERS_CSV.name}")


def get_tmdb() -> None:
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    api.dataset_download_files(TMDB_DATASET, path=str(RAW), unzip=True, quiet=False)
    if not TMDB_CSV.exists():
        found = sorted(RAW.glob("TMDB_movie_dataset*.csv"))
        raise SystemExit(f"Expected {TMDB_CSV.name}, Kaggle gave: {[f.name for f in found]}")
    print(f"TMDB: {TMDB_CSV.stat().st_size / 1e6:,.0f} MB -> {TMDB_CSV.name}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="download even if the files exist")
    force = ap.parse_args().force
    RAW.mkdir(parents=True, exist_ok=True)
    for path, fetch in ((NUMBERS_CSV, get_numbers), (TMDB_CSV, get_tmdb)):
        if path.exists() and not force:
            print(f"Already have {path.name}, skipping")
        else:
            fetch()


if __name__ == "__main__":
    main()
