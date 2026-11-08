"""Download regular-season NBA shot logs from the public shufinskiy/nba_data archive.

Usage: python -m src.download_data
"""

import tarfile
import urllib.request
from pathlib import Path

SEASONS = [2021, 2022, 2023, 2024, 2025]  # The year each season starts.
URL = "https://github.com/shufinskiy/nba_data/raw/main/datasets/shotdetail_{season}.tar.xz"
DATA_DIR = Path("data/raw")


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for season in SEASONS:
        target = DATA_DIR / f"shotdetail_{season}.csv"
        if target.exists():
            print(f"Already have {target}")
            continue
        archive = DATA_DIR / f"shotdetail_{season}.tar.xz"
        print(f"Downloading {season}-{(season + 1) % 100:02d}...")
        urllib.request.urlretrieve(URL.format(season=season), archive)
        with tarfile.open(archive) as tar:
            tar.extractall(DATA_DIR, filter="data")
        archive.unlink()
    print(f"Done. Files are in {DATA_DIR}/")


if __name__ == "__main__":
    main()
