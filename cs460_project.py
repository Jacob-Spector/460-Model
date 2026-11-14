# -*- coding: utf-8 -*-

"""CS 460 PROJECT - Local version (Jacob)"""
import json
import sklearn
import re
import sys
import tarfile
from pathlib import Path
# pandas wasn't working on my computer
#import pandas as pd 
import csv
from collections import Counter

from convert_veracity_annotations import convert_annotations

#paths
#archive goes next to this, or change the path below this
TARBALL = Path(__file__).parent / "PHEME_veracity.tar.bz2"
EXTRACT_PATH = Path(__file__).parent / "pheme_data"

#Extract (just once)
if not TARBALL.exists():
    sys.exit(f"Tarball not found: {TARBALL}")

if not EXTRACT_PATH.exists() or not any(EXTRACT_PATH.iterdir()):
    EXTRACT_PATH.mkdir(parents=True, exist_ok=True)
    print("Extracting, this might take a bit :P ")
    #"r:*" detects compression
    with tarfile.open(TARBALL, "r:*") as tar:
        members = [
            m for m in tar.getmembers()
            #avoids junk files packed into the archive from mac
            if not Path(m.name).name.startswith("._")
        ]
        #for newer python
        try:
            tar.extractall(path=EXTRACT_PATH, members = members, filter="data")
        #for older python
        except TypeError:
            tar.extractall(path=EXTRACT_PATH, members=members)

    print("Done extracting :)")
else:
    print("Already extracted, skipping")

def get_text(tweet: dict) -> str:
    extended = tweet.get("extended_tweet") or {}
    return(
        extended.get("full_text", "")
        or tweet.get("full_text", "")
        or tweet.get("text", "")
    )

def read_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def real_json_files(folder: Path):
    #All .json files under folder
    return [p for p in folder.rglob("*.json") if not p.name.startswith("._")]

#parse threads
data = []

# Find every source-tweets folder
source_folders = list(EXTRACT_PATH.rglob("source-tweets")) + list(EXTRACT_PATH.rglob("source-tweet"))

for source_folder in source_folders:
    if not source_folder.is_dir():
        continue
    
    # separates thread, category, event
    thread_folder = source_folder.parent
    category = thread_folder.parent.name.lower()
    event = thread_folder.parent.parent.name.replace("-all-rnr-threads", "")
    thread_id = thread_folder.name

    #  label w/ rumour or non-rumour
    if category not in ["rumours", "non-rumours"]:
        continue

    label = 1 if category == "rumours" else 0

    # Read the annotation file for rumor threads
    veracity = None
    annotation_file = thread_folder / "annotation.json"

    if label == 1 and annotation_file.exists():
        veracity = convert_annotations(read_json(annotation_file), string=True)

    # Read the original source tweet
    source_texts = []

    for filename in real_json_files(source_folder):
        text = get_text(read_json(filename))
        if text:
            source_texts.append(text)

    # Skip threads without source text
    if not source_texts:
        continue

    source_text = " ".join(source_texts)

    # Basic text preprocessing
    cleaned_text = source_text.lower()
    cleaned_text = re.sub(r"https?://\S+|www\.\S+", " ", cleaned_text)
    cleaned_text = re.sub(r"@\w+", " ", cleaned_text)
    cleaned_text = re.sub(r"\s+", " ", cleaned_text).strip()

    # Add one row per conversation thread
    data.append({
        "event": event,
        "thread_id": thread_id,
        "label": label,
        "label_name": "rumor" if label == 1 else "non-rumor",
        "veracity": veracity,
        "source_text": source_text,
        "text": cleaned_text
    })

    #old pandas/dataframe code
# Create the dataframe AFTER the loop
#df = pd.DataFrame(data)

#print ("Threads parsed: ", len(df))
#print(df.head())
#print(df["label_name"].value_counts())
#print(df["veracity"].value_counts(dropna=False))
#df.to_csv(Path(__file__).parent / "pheme_threads.csv", index=False)

out_path = Path(__file__).parent / "pheme_threads.csv"
fields = ["event", "thread_id", "label", "label_name", "veracity", "source_text", "text"]
with open(out_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(data)

print("Threads parsed:", len(data))
print(Counter(row["label_name"] for row in data))
print(Counter(row["veracity"] for row in data))
print("Saved pheme_threads.csv B)")