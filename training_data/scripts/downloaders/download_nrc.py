"""Downloader 8: USCG National Response Center (NRC) Incident Data (FOIAFiles)."""
import json, os, subprocess
from datetime import datetime, timezone
import requests

RAW_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "raw", "nrc"))

def run():
    os.makedirs(RAW_DIR, exist_ok=True)
    # Try most recent annual FOIA file (CY24 -> CY23 -> CY22 -> CY21)
    chosen_url, xlsx_path = None, None
    for yr in ["CY24", "CY23", "CY22", "CY21"]:
        url = f"https://nrc.uscg.mil/FOIAFiles/{yr}.xlsx"
        target = os.path.join(RAW_DIR, f"{yr}.xlsx")
        r = requests.head(url, timeout=15, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
        if r.status_code == 200:
            expected_len = int(r.headers.get("Content-Length", "0") or 0)
            if os.path.exists(target) and expected_len > 0 and os.path.getsize(target) == expected_len:
                chosen_url, xlsx_path = url, target
                break
            for attempt in range(5):
                res = subprocess.run(
                    ["curl.exe", "-fL", "-C", "-", "--retry", "3", "-A", "Mozilla/5.0 (Windows NT 10.0; Win64; x64)", "-o", target, url],
                )
                if res.returncode == 0:
                    break
            if not os.path.exists(target) or (expected_len > 0 and os.path.getsize(target) < expected_len):
                raise RuntimeError(f"Failed to download complete {url}")
            chosen_url, xlsx_path = url, target
            break

    meta = {
        "dataset_name": "U.S. Coast Guard National Response Center (NRC) Incident Data",
        "source_url": chosen_url or "https://nrc.uscg.mil/",
        "license": "US Federal Government Public Domain (17 U.S.C. 105)",
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "raw_file": xlsx_path,
    }
    with open(os.path.join(RAW_DIR, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print("NRC downloaded:", xlsx_path)

if __name__ == "__main__":
    run()
