"""Downloader 4: U.S. Chemical Safety Board (CSB) Investigations."""
import csv, json, os
from datetime import datetime, timezone
import requests
from bs4 import BeautifulSoup

RAW_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "raw", "csb"))

def run():
    os.makedirs(RAW_DIR, exist_ok=True)
    csv_path = os.path.join(RAW_DIR, "csb_investigations.csv")
    url = "https://www.csb.gov/investigations/completed-investigations/"
    if not os.path.exists(csv_path):
        resp = requests.get(url, headers={"User-Agent": "SafetyAI-Research/1.0"}, timeout=20)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "lxml")
        records, seen = [], set()
        for a in soup.find_all("a", href=True):
            href = a["href"]
            if href.startswith("/") and href.count("/") >= 2 and "investigation" not in href.lower() and not any(
                s in href.lower() for s in ["/news", "/videos", "/about", "/contact", "/assets", "/file.aspx", "/search"]
            ):
                title = " ".join(a.get_text(" ", strip=True).split())
                if len(title) < 12 or title.lower() in ["read more", "view details", "learn more"]:
                    continue
                full_url = f"https://www.csb.gov{href}"
                if full_url in seen:
                    continue
                seen.add(full_url)
                parent_text = " ".join(a.parent.get_text(" ", strip=True).split()) if a.parent else title
                records.append({"source_id": f"CSB-{len(records)+1:04d}", "title": title, "narrative": parent_text, "source_url": full_url})
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["source_id", "title", "narrative", "source_url"])
            w.writeheader()
            w.writerows(records)
    meta = {
        "dataset_name": "U.S. Chemical Safety Board (CSB) Investigations",
        "source_url": url,
        "license": "US Federal Government Public Domain (17 U.S.C. 105)",
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "raw_file": csv_path,
    }
    with open(os.path.join(RAW_DIR, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print("CSB ready:", csv_path)

if __name__ == "__main__":
    run()
