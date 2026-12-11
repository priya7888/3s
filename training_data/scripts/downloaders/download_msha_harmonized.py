"""Downloader 3: Harmonized MSHA Accident Narrative Dataset (SpecStreamAI/us-mines-msha-safety)."""
import json, os
from datetime import datetime, timezone
from huggingface_hub import hf_hub_download

RAW_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "raw", "msha_harmonized"))

def run():
    os.makedirs(RAW_DIR, exist_ok=True)
    csv_path = hf_hub_download("SpecStreamAI/us-mines-msha-safety", "sample.csv", repo_type="dataset", local_dir=RAW_DIR)
    hf_hub_download("SpecStreamAI/us-mines-msha-safety", "README.md", repo_type="dataset", local_dir=RAW_DIR)
    meta = {
        "dataset_name": "Harmonized MSHA Accident Narrative Dataset (SpecStreamAI/us-mines-msha-safety)",
        "source_url": "https://huggingface.co/datasets/SpecStreamAI/us-mines-msha-safety",
        "license": "CC-BY-4.0",
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "raw_file": csv_path,
    }
    with open(os.path.join(RAW_DIR, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print("Harmonized MSHA downloaded:", csv_path)

if __name__ == "__main__":
    run()
