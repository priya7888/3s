"""
Public Industrial Safety Dataset Downloader
===========================================
Downloads publicly accessible real-world safety datasets into training_data/raw/
with full source provenance, license tracking, and zero fabrication.
"""

import csv
import json
import os
import re
from datetime import datetime
from typing import List, Dict, Any

import requests
from bs4 import BeautifulSoup
from huggingface_hub import hf_hub_download

RAW_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "raw"))


def download_hf_osha_enriched(target_rows: int = 1500) -> Dict[str, Any]:
    out_dir = os.path.join(RAW_DIR, "osha_enriched")
    os.makedirs(out_dir, exist_ok=True)

    readme_path = hf_hub_download(
        repo_id="masonmarker/osha-severe-injury-reports-enriched",
        filename="README.md",
        repo_type="dataset",
        local_dir=out_dir,
    )

    # Fetch real OSHA Severe Injury Enriched rows via HuggingFace Datasets Server API
    # (avoids native pyarrow DLLs blocked by Windows Application Control)
    rows: List[Dict[str, Any]] = []
    batch_size = 100
    for offset in range(0, target_rows, batch_size):
        api_url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset=masonmarker%2Fosha-severe-injury-reports-enriched"
            f"&config=default&split=data&offset={offset}&length={batch_size}"
        )
        resp = requests.get(api_url, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        batch = [item["row"] for item in data.get("rows", [])]
        if not batch:
            break
        rows.extend(batch)

    csv_path = os.path.join(out_dir, "osha_enriched_raw.csv")
    if rows:
        fieldnames = list(rows[0].keys())
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    return {
        "source": "HuggingFace: masonmarker/osha-severe-injury-reports-enriched (OSHA Severe Injury Reports)",
        "url": "https://huggingface.co/datasets/masonmarker/osha-severe-injury-reports-enriched",
        "license": "MIT (underlying OSHA records: US Federal Public Domain / 17 U.S.C. 105)",
        "local_path": csv_path,
        "readme_path": readme_path,
        "record_count": len(rows),
        "columns": list(rows[0].keys()) if rows else [],
        "status": "DOWNLOADED",
    }


def download_csb_investigations() -> Dict[str, Any]:
    out_dir = os.path.join(RAW_DIR, "csb")
    os.makedirs(out_dir, exist_ok=True)
    url = "https://www.csb.gov/investigations/completed-investigations/"
    headers = {"User-Agent": "SafetyAI-Academic-Research/1.0"}
    resp = requests.get(url, headers=headers, timeout=20)
    resp.raise_for_status()

    soup = BeautifulSoup(resp.text, "lxml")
    records: List[Dict[str, str]] = []
    seen_urls = set()

    for a in soup.find_all("a", href=True):
        href = a["href"]
        if href.startswith("/") and href.count("/") >= 2 and "investigation" not in href.lower() and not any(
            skip in href.lower() for skip in ["/news", "/videos", "/about", "/contact", "/assets", "/file.aspx", "/search"]
        ):
            title = " ".join(a.get_text(" ", strip=True).split())
            if len(title) < 12 or title.lower() in ["read more", "view details", "learn more"]:
                continue
            full_url = f"https://www.csb.gov{href}"
            if full_url in seen_urls:
                continue
            seen_urls.add(full_url)
            parent_text = " ".join(a.parent.get_text(" ", strip=True).split()) if a.parent else title
            records.append({
                "source_id": f"CSB-{len(records)+1:04d}",
                "title": title,
                "narrative": parent_text,
                "source_url": full_url,
            })

    csv_path = os.path.join(out_dir, "csb_investigations.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["source_id", "title", "narrative", "source_url"])
        writer.writeheader()
        writer.writerows(records)

    return {
        "source": "U.S. Chemical Safety and Hazard Investigation Board (CSB)",
        "url": url,
        "license": "US Federal Government Public Domain (17 U.S.C. 105)",
        "local_path": csv_path,
        "record_count": len(records),
        "status": "DOWNLOADED",
    }


def download_firelifeandsafety_index() -> Dict[str, Any]:
    out_dir = os.path.join(RAW_DIR, "firelifeandsafety")
    os.makedirs(out_dir, exist_ok=True)
    url = "https://www.firelifeandsafety.com/reports/industrial-fire-and-explosion-investigations/"
    headers = {"User-Agent": "SafetyAI-Academic-Research/1.0"}
    resp = requests.get(url, headers=headers, timeout=20)
    resp.raise_for_status()

    soup = BeautifulSoup(resp.text, "lxml")
    records: List[Dict[str, str]] = []
    seen = set()
    for heading in soup.find_all(["h2", "h3", "li", "a"]):
        txt = " ".join(heading.get_text(" ", strip=True).split())
        if len(txt) > 30 and any(k in txt.lower() for k in ["fire", "explosion", "plant", "refinery", "chemical", "dust", "tank", "warehouse", "pipeline"]):
            if txt not in seen:
                seen.add(txt)
                href = heading.get("href", "") if heading.name == "a" else ""
                records.append({
                    "source_id": f"FLS-{len(records)+1:04d}",
                    "narrative": txt,
                    "source_url": href or url,
                })

    csv_path = os.path.join(out_dir, "firelifeandsafety_reports.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["source_id", "narrative", "source_url"])
        writer.writeheader()
        writer.writerows(records)

    return {
        "source": "Fire, Life and Safety - Industrial Fire and Explosion Investigations",
        "url": url,
        "license": "Public web page (reference/summary extraction; copyright retained by publisher)",
        "local_path": csv_path,
        "record_count": len(records),
        "status": "DOWNLOADED",
    }


def main():
    os.makedirs(RAW_DIR, exist_ok=True)
    results = []

    results.append(download_hf_osha_enriched())
    try:
        results.append(download_csb_investigations())
    except Exception as e:
        results.append({"source": "CSB Investigations", "status": f"FAILED: {e}"})
    try:
        results.append(download_firelifeandsafety_index())
    except Exception as e:
        results.append({"source": "FireLifeSafety", "status": f"FAILED: {e}"})

    # Record OSHA direct portal status honestly
    results.append({
        "source": "OSHA Direct Portal (osha.gov/severe-injury-reports & osha.gov/data)",
        "url": "https://www.osha.gov/severe-injury-reports",
        "license": "US Federal Public Domain (17 U.S.C. 105)",
        "local_path": "N/A (HTTP 403 to automated HTTP requests; covered via MIT-licensed HuggingFace OSHA Enriched Parquet)",
        "record_count": 0,
        "status": "SKIPPED_HTTP_403_COVERED_BY_HF_MIRROR",
    })

    meta_path = os.path.join(RAW_DIR, "download_manifest.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump({"downloaded_at": datetime.utcnow().isoformat(), "sources": results}, f, indent=2)

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
