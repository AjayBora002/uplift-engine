from pathlib import Path

import requests
from dotenv import load_dotenv

URL = "http://go.criteo.net/criteo-research-uplift-v2.1.csv.gz"
RAW_DIR = Path("data/raw")
OUTPUT_PATH = RAW_DIR / "criteo-research-uplift-v2.1.csv.gz"


def main():
    load_dotenv()
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    if OUTPUT_PATH.exists():
        print(f"Dataset already downloaded: {OUTPUT_PATH}")
        return

    print(f"Downloading dataset from: {URL}")

    with requests.get(URL, stream=True, timeout=120) as response:
        response.raise_for_status()

        with open(OUTPUT_PATH, "wb") as file:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                file.write(chunk)

    print(f"Dataset saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()