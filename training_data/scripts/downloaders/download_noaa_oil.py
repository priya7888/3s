"""Downloader 6: NOAA Oil Spill Incident Data (incidentnews.noaa.gov/raw/incidents.csv)."""
import json, os
from datetime import datetime, timezone
import requests

RAW_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "raw", "noaa_oil"))

def run():
    os.makedirs(RAW_DIR, exist_ok=True)
    csv_path = os.path.join(RAW_DIR, "incidents.csv")
    url = "https://incidentnews.noaa.gov/raw/incidents.csv"
    if not os.path.exists(csv_path):
        with requests.get(url, stream=True, timeout=60, headers={"User-Agent": "SafetyAI-Research/1.0"}) as r:
            r.raise_for_status()
            with open(csv_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=512 * 1024):
                    if chunk:
                        f.write(chunk)
    meta = {
        "dataset_name": "NOAA Oil Spill Incident Data (OR&R IncidentNews)",
        "source_url": url,
        "license": "US Federal Government Public Domain (17 U.S.C. 105)",
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "raw_file": csv_path,
    }
    with open(os.path.join(RAW_DIR, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print("NOAA Oil Spill downloaded:", csv_path)

if __name__ == "__main__":
    run()
