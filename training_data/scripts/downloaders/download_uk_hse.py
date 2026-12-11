"""Downloader 7: UK HSE RIDDOR Statistical Tables (ridkind.xlsx)."""
import json, os
from datetime import datetime, timezone
import requests

RAW_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "raw", "uk_hse"))

def run():
    os.makedirs(RAW_DIR, exist_ok=True)
    xlsx_path = os.path.join(RAW_DIR, "ridkind.xlsx")
    url = "https://www.hse.gov.uk/statistics/assets/docs/ridkind.xlsx"
    if not os.path.exists(xlsx_path):
        r = requests.get(url, timeout=30, headers={"User-Agent": "SafetyAI-Research/1.0"})
        r.raise_for_status()
        with open(xlsx_path, "wb") as f:
            f.write(r.content)
    meta = {
        "dataset_name": "UK HSE RIDDOR Injuries by Kind of Accident (ridkind.xlsx)",
        "source_url": url,
        "license": "UK Open Government Licence v3.0 (OGL)",
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "raw_file": xlsx_path,
    }
    with open(os.path.join(RAW_DIR, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print("UK HSE RIDDOR downloaded:", xlsx_path)

if __name__ == "__main__":
    run()
