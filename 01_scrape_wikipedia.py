"""
Step 1 — Scrape Wikipedia articles via the BrightData Dataset API.

If no snapshot exists yet, a new crawl job is triggered for the keywords
listed in keywords.xlsx.  On subsequent runs the script checks whether the
snapshot is ready and, when it is, downloads the raw data to the datasets/
folder for use in step 2.
"""

from dotenv import load_dotenv
import os
import requests
import json
import pandas as pd
import glob

pd.options.mode.chained_assignment = None
load_dotenv()

# ── BrightData auth headers ────────────────────────────────────────────────────

_api_key = os.getenv("BRIGHTDATA_API_KEY")

headers = {
    "Authorization": f"Bearer {_api_key}",
    "Content-Type": "application/json",
}
headers_status = {
    "Authorization": f"Bearer {_api_key}",
}

# ── Load keyword list ──────────────────────────────────────────────────────────

keywords = pd.read_excel("keywords.xlsx")

snapshot_file = os.getenv("SNAPSHOT_STORAGE_FILE")
dataset_folder = os.getenv("DATASET_STORAGE_FOLDER")

# ── Trigger a new snapshot if none exists ─────────────────────────────────────

if not os.path.isfile(snapshot_file):
    params = {
        "dataset_id": "gd_lr9978962kkjr3nx49",
        "include_errors": "true",
        "type": "discover_new",
        "discover_by": "keyword",
    }

    payload = [
        {
            "keyword": keywords.loc[i, "Keyword"],
            "pages_load": str(keywords.loc[i, "Pages"]),
        }
        for i in keywords.index
    ]

    response = requests.post(
        "https://api.brightdata.com/datasets/v3/trigger",
        params=params,
        headers=headers,
        json=payload,
    )

    snapshot_id = json.loads(response.content)["snapshot_id"]

    with open(snapshot_file, "w") as f:
        f.write(snapshot_id)

    print(f"Snapshot triggered: {snapshot_id}")
    print("Run this script again once the crawl is complete.")

# ── Poll status and download when ready ───────────────────────────────────────

else:
    with open(snapshot_file, "r") as f:
        snapshot_id = f.read().strip()

    response = requests.get(
        f"https://api.brightdata.com/datasets/v3/progress/{snapshot_id}",
        headers=headers_status,
    )
    status = response.json()["status"]
    print(f"Snapshot status: {status}")

    if status == "ready":
        print("Snapshot ready — downloading data …")

        # Clear any stale files from a previous partial download
        for old_file in glob.glob(dataset_folder + "*"):
            os.remove(old_file)

        if not os.path.exists(dataset_folder):
            os.makedirs(dataset_folder)

        data_response = requests.get(
            f"https://api.brightdata.com/datasets/v3/snapshot/{snapshot_id}",
            headers=headers,
        )

        with open(dataset_folder + "data.txt", "wb") as f:
            f.write(data_response.content)

        print(f"Data written to {dataset_folder}data.txt")
    else:
        print("Snapshot not ready yet — try again in a few minutes.")
