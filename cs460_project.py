# -*- coding: utf-8 -*-
#CS 460 PROJECT - data extraction (v2)

#builds pheme_threads.csv with ONE ROW PER THREAD unlike to v1 it now also read the replies , structure.json, and source tweet metadata

#enw columns:
#  reply_text          cleaned text of all replies joined together
#  src_* / rep_*       numeric features (see SRC_NUM / REP_NUM below)
import json
import re
import sys
import tarfile
import csv
from datetime import datetime
from pathlib import Path
from collections import Counter

import numpy as np

from convert_veracity_annotations import convert_annotations

#paths
TARBALL = Path(__file__).parent / "PHEME_veracity.tar.bz2"
EXTRACT_PATH = Path(__file__).parent / "pheme_data"

#settings
#Hashtag text like #charliehebdo identifies the event, which lets a model memoriz events instead of learning things that transfer. False = replace hashtags with a token.
KEEP_HASHTAG_TEXT = False

#words that might show up when people deny/support/ question a claim
#These are simple lists, and given this dataset doesn't actually have labeled stances, so any resulting features are weak
DENY_RE = re.compile(
    r"\b(fake|false|hoax|not true|untrue|lie|lies|lying|debunk\w*|bs|bullshit|"
    r"nonsense|wrong|doubt\w*|unconfirmed|unverified|rumou?rs?|no evidence|photoshop\w*)\b")
SUPPORT_RE = re.compile(
    r"\b(confirmed|confirms|confirm|true|indeed|official\w*|according to|breaking|"
    r"reports?|reportedly|yes)\b")

SRC_NUM = ["src_followers", "src_friends", "src_statuses", "src_verified",
           "src_account_age_days", "src_has_media", "src_n_urls", "src_n_mentions",
           "src_n_hashtags", "src_n_words", "src_has_question", "src_n_exclaim",
           "src_is_rt", "src_upper_ratio"]
REP_NUM = ["rep_n_replies", "rep_n_users", "rep_frac_question", "rep_frac_deny",
           "rep_frac_support", "rep_frac_verified", "rep_mean_followers",
           "rep_first_delay_s", "rep_median_delay_s", "rep_duration_s", "rep_max_depth"]

#extract (just once)
#unzips the PHEME tarball into pheme_data, skips if it exists
#the ._ skip thing is to filter out junk files from mac cause they'd break parsing

if not TARBALL.exists() and not EXTRACT_PATH.exists():
    sys.exit(f"Tarball not found: {TARBALL}")

if not EXTRACT_PATH.exists() or not any(EXTRACT_PATH.iterdir()):
    EXTRACT_PATH.mkdir(parents=True, exist_ok=True)
    print("Extracting, this might take a bit :P ")
    with tarfile.open(TARBALL, "r:*") as tar:
        members = [m for m in tar.getmembers()
                   if not Path(m.name).name.startswith("._")]  # mac junk files
        try:
            tar.extractall(path=EXTRACT_PATH, members=members, filter="data")  # newer python
        except TypeError:
            tar.extractall(path=EXTRACT_PATH, members=members)  # older python
    print("Done extracting :)")
else:
    print("Already extracted, skipping")


# helpers

#returs the full tweet text, long tweets are stored in different fields so
#extended, full_text, text are all checked
def get_text(tweet: dict) -> str:
    extended = tweet.get("extended_tweet") or {}
    return (extended.get("full_text", "")
            or tweet.get("full_text", "")
            or tweet.get("text", ""))

#opens one .json file and returns it as a python dict
def read_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

# erturns every .json file under a folder (sorted so its repeatable), skippin g the junk ._ files
def real_json_files(folder: Path):
    return sorted(p for p in folder.rglob("*.json") if not p.name.startswith("._"))


def clean_text(text: str) -> str:
    #Lowercase, but keep the presence of links/mentions/hashtags as tokens
    #instead of deleting them (v1 deleted them, which threw away signal).
    #Hashtags are off by default though since they often name the event, 
    #and can hurt testing by causing the moidel to memorize one event
    #canbe turned on/off with KEEP_HASHTAG_TEXT
    t = text.lower()
    t = re.sub(r"https?://\S+|www\.\S+", " urltoken ", t)
    t = re.sub(r"@\w+", " mentiontoken ", t)
    if KEEP_HASHTAG_TEXT:
        t = t.replace("#", " ")
    else:
        t = re.sub(r"#\w+", " hashtagtoken ", t)
    return re.sub(r"\s+", " ", t).strip()

def parse_time(s):
    #Twitter format: 'Wed Jan 07 11:06:15 +0000 2015' -> datetime (or None).
    try:
        return datetime.strptime(s, "%a %b %d %H:%M:%S %z %Y")
    except (TypeError, ValueError):
        return None
#how many levels the reply tree goes (reply to a reply to a reply etc.)
#Works recursively on the nestted dict from structure.json, empty node is depth 0
def tree_depth(node) -> int:
    if isinstance(node, dict) and node:
        return 1 + max(tree_depth(v) for v in node.values())
    return 0

#Converts a value  to float
def num(x, default=0.0):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


#builds teh numeric features for the source tweet: account size (followers , friends, statuses),
#verified or not, account age at the time of the tweet, media/link/mention/hashtag counts, length, question/exclamation counts
#whether its a retweet, and the fraction of letters that are uppeercase
#missing fields default to 0 so a funky tweet doesn't crash the run
def source_features(tweet: dict, raw_text: str) -> dict:
    user = tweet.get("user") or {}
    ent = tweet.get("entities") or {}
    ext = tweet.get("extended_entities") or {}
    t_tweet, t_user = parse_time(tweet.get("created_at")), parse_time(user.get("created_at"))
    age = (t_tweet - t_user).days if (t_tweet and t_user) else 0
    letters = [c for c in raw_text if c.isalpha()]
    return {
        "src_followers": num(user.get("followers_count")),
        "src_friends": num(user.get("friends_count")),
        "src_statuses": num(user.get("statuses_count")),
        "src_verified": 1.0 if user.get("verified") else 0.0,
        "src_account_age_days": max(0, age),
        "src_has_media": 1.0 if (ent.get("media") or ext.get("media")) else 0.0,
        "src_n_urls": len(ent.get("urls") or []),
        "src_n_mentions": len(ent.get("user_mentions") or []),
        "src_n_hashtags": len(ent.get("hashtags") or []),
        "src_n_words": len(raw_text.split()),
        "src_has_question": 1.0 if "?" in raw_text else 0.0,
        "src_n_exclaim": raw_text.count("!"),
        "src_is_rt": 1.0 if raw_text.lower().startswith("rt @") else 0.0,
        "src_upper_ratio": (sum(c.isupper() for c in letters) / len(letters)) if letters else 0.0,
    }

#Builds numeric features from a thread's replies and also returns the reply text joined together
#features: reply count, unique users, fraction ith question marks, fraction matching any of the deny/support words,
#fraction from verified accounts, mean follower count, and timing of replies (delay between first/median reply and total duration in seconds after the original tweet)
#a thread with no replies gets all zeros and an empty string
def reply_features(reply_tweets: list, src_time, structure_depth: int):
#Returns (numeric feature dict, joined cleaned reply text).
    n = len(reply_tweets)
    feats = {k: 0.0 for k in REP_NUM}
    feats["rep_max_depth"] = structure_depth
    if n == 0:
        return feats, ""

    raw = [get_text(t) for t in reply_tweets]
    lowered = [r.lower() for r in raw]
    users = [t.get("user") or {} for t in reply_tweets]
    times = [parse_time(t.get("created_at")) for t in reply_tweets]
    delays = sorted((t - src_time).total_seconds() for t in times if t and src_time)
    delays = [max(0.0, d) for d in delays]

    feats["rep_n_replies"] = n
    feats["rep_n_users"] = len({u.get("id_str") or u.get("id") for u in users})
    feats["rep_frac_question"] = sum("?" in r for r in raw) / n
    feats["rep_frac_deny"] = sum(bool(DENY_RE.search(r)) for r in lowered) / n
    feats["rep_frac_support"] = sum(bool(SUPPORT_RE.search(r)) for r in lowered) / n
    feats["rep_frac_verified"] = sum(bool(u.get("verified")) for u in users) / n
    feats["rep_mean_followers"] = float(np.mean([num(u.get("followers_count")) for u in users]))
    if delays:
        feats["rep_first_delay_s"] = delays[0]
        feats["rep_median_delay_s"] = float(np.median(delays))
        feats["rep_duration_s"] = delays[-1]
    return feats, clean_text(" ".join(raw))

#parse threads
#goes through every thread folder and builds one row per thread
#folder layout is event/category/thread_id, so the event and rumor/non-rumor label come from thje path
#veracity (true/false/unverified) only exists for rumor threads, from annotation.json
data = []
source_folders = list(EXTRACT_PATH.rglob("source-tweets")) + list(EXTRACT_PATH.rglob("source-tweet"))

for source_folder in source_folders:
    if not source_folder.is_dir():
        continue

    thread_folder = source_folder.parent
    category = thread_folder.parent.name.lower()
    event = thread_folder.parent.parent.name.replace("-all-rnr-threads", "")
    thread_id = thread_folder.name

    if category not in ["rumours", "non-rumours"]:
        continue
    label = 1 if category == "rumours" else 0

    veracity = None
    annotation_file = thread_folder / "annotation.json"
    if label == 1 and annotation_file.exists():
        veracity = convert_annotations(read_json(annotation_file), string=True)

    # source tweet(s)
    source_tweets = [read_json(p) for p in real_json_files(source_folder)]
    source_texts = [get_text(t) for t in source_tweets if get_text(t)]
    if not source_texts:
        continue
    source_text = " ".join(source_texts)
    src_tweet = source_tweets[0]

    # replies live in "reactions" (or "reaction")
    reply_tweets = []
    for name in ("reactions", "reaction"):
        folder = thread_folder / name
        if folder.is_dir():
            reply_tweets += [read_json(p) for p in real_json_files(folder)]

    # reply tree depth from structure.json (0 if missing)
    depth = 0
    structure_file = thread_folder / "structure.json"
    #the -1 here is because the top level is teh source tweet itself, not a reply
    if structure_file.exists():
        try:
            depth = max(0, tree_depth(read_json(structure_file)) - 1)
        except (json.JSONDecodeError, RecursionError):
            depth = 0

    rep_feats, reply_text = reply_features(reply_tweets, parse_time(src_tweet.get("created_at")), depth)

    row = {
        "event": event,
        "thread_id": thread_id,
        "label": label,
        "label_name": "rumor" if label == 1 else "non-rumor",
        "veracity": veracity,
        "source_text": source_text,
        "text": clean_text(source_text),
        "reply_text": reply_text,
    }
    row.update(source_features(src_tweet, source_text))
    row.update(rep_feats)
    data.append(row)

#Writes pheme_threads.csv, which 460-Model_mk2.py reads, Column order is fixed here.
out_path = Path(__file__).parent / "pheme_threads.csv"
fields = (["event", "thread_id", "label", "label_name", "veracity",
           "source_text", "text", "reply_text"] + SRC_NUM + REP_NUM)
with open(out_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(data)

print("Threads parsed:", len(data))
print(Counter(r["label_name"] for r in data))
print(Counter(r["veracity"] for r in data))
print("Threads with at least one reply:", sum(r["rep_n_replies"] > 0 for r in data))
print("Saved pheme_threads.csv B)")