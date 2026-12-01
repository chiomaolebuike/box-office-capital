"""Download the raw data into data/raw/.

Run from economics-of-cinema/:
    python -m src.download_data

Fetches:
    TMDB_movie_dataset_v11.csv          from Kaggle, through the Kaggle API (needs a free Kaggle account)
    the_numbers_movie_budgets_2022.csv  The Numbers budgets (Nov 2022 snapshot) from the classdata
                                        R package by Heike Hofmann (CC BY 4.0), converted to CSV
    CPIAUCSL.csv                        from FRED (no account needed)

Needs two extra packages that the analysis itself doesn't use:
    pip install kaggle pyreadr

Kaggle credentials are read from the KAGGLE_USERNAME and KAGGLE_KEY environment variables or from
~/.kaggle/kaggle.json. They are never stored in this repo.
"""

import sys
import time
import urllib.request
from datetime import date
from pathlib import Path

RAW = Path("data/raw")

KAGGLE_DATASET = "asaniczka/tmdb-movies-dataset-2023-930k-movies"
TMDB_FILE = "TMDB_movie_dataset_v11.csv"
CPI_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=CPIAUCSL"
CPI_FILE = "CPIAUCSL.csv"
NUMBERS_URL = "https://raw.githubusercontent.com/heike/classdata/main/data/budget.rda"
NUMBERS_FILE = "the_numbers_movie_budgets_2022.csv"


def download_tmdb() -> None:
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError:
        sys.exit("The Kaggle package isn't installed. Run: pip install kaggle")

    api = KaggleApi()
    api.authenticate()  # fails with a clear message if no credentials are set up
    print(f"Downloading {KAGGLE_DATASET} from Kaggle (about 200 MB zipped)...")
    api.dataset_download_files(KAGGLE_DATASET, path=str(RAW), unzip=True, quiet=False)
    if not (RAW / TMDB_FILE).exists():
        found = [p.name for p in RAW.glob("*.csv")]
        sys.exit(f"Expected {TMDB_FILE} but the download contained {found}. "
                 "The dataset may have been renamed: update TMDB_FILE in src/clean.py.")


# Some sites (FRED included) drop connections from clients that don't look like a browser.
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/131.0 Safari/537.36",
    "Accept": "text/csv,text/plain,*/*",
}


def fetch(url: str, destination: Path, attempts: int = 3) -> None:
    """Download url to destination, retrying a few times on a dropped connection."""
    for attempt in range(1, attempts + 1):
        try:
            request = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(request, timeout=60) as response:
                data = response.read()
            destination.write_bytes(data)
            return
        except OSError as error:  # covers dropped connections, timeouts and HTTP errors
            if attempt == attempts:
                raise
            print(f"  Attempt {attempt} failed ({error.__class__.__name__}), retrying...")
            time.sleep(2 * attempt)


def download_numbers() -> None:
    try:
        import pyreadr
    except ImportError:
        sys.exit("The pyreadr package isn't installed. Run: pip install pyreadr")

    print("Downloading The Numbers budgets from the classdata package...")
    rda = RAW / "budget.rda"
    fetch(NUMBERS_URL, rda)
    budget = pyreadr.read_r(str(rda))["budget"]
    budget.to_csv(RAW / NUMBERS_FILE, index=False)
    rda.unlink()
    print(f"Saved {len(budget):,} films to {NUMBERS_FILE}")


def download_cpi() -> None:
    print("Downloading US CPI (CPIAUCSL) from FRED...")
    try:
        fetch(CPI_URL, RAW / CPI_FILE)
    except OSError as error:
        print(f"  Couldn't download from FRED ({error}).\n"
              "  Get it by hand instead: open https://fred.stlouisfed.org/series/CPIAUCSL,\n"
              f"  click Download -> CSV, and save the file as data/raw/{CPI_FILE}")


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    if (RAW / TMDB_FILE).exists():
        print(f"{TMDB_FILE} already present, skipping. Delete it to download a fresh copy.")
    else:
        download_tmdb()
    download_numbers()
    download_cpi()

    print(f"\nDownloaded on {date.today()}. Note this date: the Kaggle dataset is updated daily.")


if __name__ == "__main__":
    main()
