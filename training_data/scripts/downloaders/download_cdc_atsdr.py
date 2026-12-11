"""Downloader 5: CDC Acute Toxic Substance Releases (ATSDR NTSIP / EPHT)."""
import json, os
from datetime import datetime, timezone
import requests

RAW_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "raw", "cdc_atsdr"))

def run():
    os.makedirs(RAW_DIR, exist_ok=True)
    # Check CDC EPHT public API for Acute Toxic Substance Releases
    url = "https://ephtracking.cdc.gov/apigateway/api/v1/contentareas/json"
    status_note = "unavailable"
    try:
        r = requests.get(url, timeout=15, headers={"User-Agent": "SafetyAI-Research/1.0"})
        if r.status_code == 200:
            with open(os.path.join(RAW_DIR, "epht_content_areas.json"), "w", encoding="utf-8") as f:
                f.write(r.text)
            status_note = "EPHT content metadata downloaded; note that granular ATSDR NTSIP incident narratives require restricted-use microdata request and are not available as a public bulk CSV."
        else:
            status_note = f"HTTP {r.status_code} from EPHT API; granular NTSIP incident microdata is restricted-access."
    except Exception as e:
        status_note = f"Error checking CDC EPHT: {e}"

    meta = {
        "dataset_name": "CDC Acute Toxic Substance Releases (ATSDR NTSIP / EPHT)",
        "source_url": "https://www.cdc.gov/ephtracking",
        "license": "US Federal Government Public Domain (17 U.S.C. 105); granular microdata restricted-use",
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "status": status_note,
        "record_count": 0,
    }
    with open(os.path.join(RAW_DIR, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print("CDC ATSDR status recorded:", status_note)

if __name__ == "__main__":
    run()
