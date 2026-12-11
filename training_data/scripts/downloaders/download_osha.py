"""Downloader 1: OSHA Severe Injury Reports (via MIT-licensed HF enriched dataset)."""
import csv, json, os
from datetime import datetime, timezone
import requests
from huggingface_hub import hf_hub_download

RAW_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "raw", "osha_enriched"))

def run(target_rows: int = 1500):
    os.makedirs(RAW_DIR, exist_ok=True)
    csv_path = os.path.join(RAW_DIR, "osha_enriched_raw.csv")
    if not os.path.exists(csv_path):
        hf_hub_download("masonmarker/osha-severe-injury-reports-enriched", "README.md", repo_type="dataset", local_dir=RAW_DIR)
        rows = []
        for offset in range(0, target_rows, 100):
            url = f"https://datasets-server.huggingface.co/rows?dataset=masonmarker%2Fosha-severe-injury-reports-enriched&config=default&split=data&offset={offset}&length=100"
            r = requests.get(url, timeout=30)
            r.raise_for_status()
            batch = [x["row"] for x in r.json().get("rows", [])]
            if not batch:
                break
            rows.extend(batch)
        if rows:
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
    meta = {
        "dataset_name": "OSHA Severe Injury Reports (Enriched)",
        "source_url": "https://huggingface.co/datasets/masonmarker/osha-severe-injury-reports-enriched",
        "license": "MIT (underlying OSHA records: US Federal Public Domain, 17 U.S.C. 105)",
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "raw_file": csv_path,
    }
    with open(os.path.join(RAW_DIR, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print("OSHA ready:", csv_path)

if __name__ == "__main__":
    run()
