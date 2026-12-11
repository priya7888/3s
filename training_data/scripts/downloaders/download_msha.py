"""Downloader 2: MSHA Accident and Injury Data (official DOL/MSHA Accidents.zip)."""
import json, os, subprocess, zipfile
from datetime import datetime, timezone

RAW_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "raw", "msha"))

def run():
    os.makedirs(RAW_DIR, exist_ok=True)
    zip_path = os.path.join(RAW_DIR, "Accidents.zip")
    url = "https://arlweb.msha.gov/OpenGovernmentData/DataSets/Accidents.zip"
    if not os.path.exists(zip_path) or os.path.getsize(zip_path) == 0:
        subprocess.run(
            ["curl.exe", "-fL", "--retry", "3", "-A", "Mozilla/5.0 (Windows NT 10.0; Win64; x64)", "-o", zip_path, url],
            check=True,
        )
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(RAW_DIR)
        extracted = zf.namelist()
    meta = {
        "dataset_name": "MSHA Accident and Injury Data (30 CFR Part 50)",
        "source_url": url,
        "license": "US Federal Government Public Domain (17 U.S.C. 105)",
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "raw_file": zip_path,
        "extracted_files": extracted,
    }
    with open(os.path.join(RAW_DIR, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print("MSHA downloaded & extracted:", extracted)

if __name__ == "__main__":
    run()
