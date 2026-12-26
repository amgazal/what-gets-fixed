"""Turn raw bug reports into one row per person who asked for help."""
import json
import re
from pathlib import Path

import pandas as pd

FILES = {"Firefox": "firefox/Firefox_bugs.csv.zip", "Thunderbird": "thunderbird/Thunderbird_bugs.csv"}
START, END = "2020-01-01", "2024-03-05"  # the records stop on 5 March 2025, so everyone gets a full year

FORM = re.compile(
    r"Steps to reproduce:\s*(.*?)\s*(?:Actual results:\s*(.*?)\s*)?(?:Expected results:\s*(.*))?$", re.S | re.I)
# People who quote Mozilla's own source code, patches or other bug numbers know the project from the inside.
INSIDER = re.compile(
    r"searchfox|\bpatch\b|hg\.mozilla|phabricator|mozregression|mozilla-central|comm-central|\./mach|source code|"
    r"\w\.(?:jsm|cpp|mjs|ftl|xhtml)\b|refactor|\bunused\b|\bbug \d{5,}", re.I)

# What a help desk would want to know. Each rule reads only what the person typed.
# The web page uses the same file, so the two can't drift apart.
RULES = json.loads(Path(__file__).with_name("rules.json").read_text())
_compiled = {name: re.compile(rule, re.I | re.M | re.A) for name, rule in RULES.items()}


def without_checklist(text):
    """The report with the checklist phrases taken out, so the topic isn't measured from the same words."""
    for rule in _compiled.values():
        text = rule.sub(" ", text)
    return re.sub(r"\b(?:updat|upgrad|version|regress)\w*", " ", text, flags=re.I)


def split_form(text):
    """The three boxes of Mozilla's guided form, as typed."""
    found = FORM.search(text.replace("\r", ""))
    return tuple((part or "").strip() for part in found.groups()) if found else ("", "", "")


def describe(boxes):
    """Which of the things a help desk asks for does this report contain?"""
    text = "\n".join(boxes)
    row = {name: bool(rule.search(text)) for name, rule in _compiled.items()}
    row["words"] = len(text.split())
    return row


def system(agent):
    for name, mark in (("Windows", "Windows"), ("Android", "Android"), ("Mac", "Mac OS"), ("Linux", "Linux")):
        if mark in agent:
            return name
    return "Other"


def load(folder):
    """Every guided report in the window, with the outcome one year later. Also returns the count at each step."""
    frames = []
    for product, name in FILES.items():
        frame = pd.read_csv(Path(folder) / name, low_memory=False)
        frames.append(frame.assign(product=product))
    raw = pd.concat(frames, ignore_index=True).drop_duplicates("Issue id")
    raw["Description"] = raw.Description.fillna("")
    counts = {"all reports": len(raw)}
    raw = raw[raw.Description.str.startswith("User Agent:")]
    counts["sent through the guided form"] = len(raw)
    raw["created"] = pd.to_datetime(raw.Created, utc=True, format="mixed")
    raw["resolved"] = pd.to_datetime(raw.Resolved, utc=True, format="mixed", errors="coerce")
    raw = raw[(raw.created >= START) & (raw.created < END)]
    counts["with a full year to be fixed"] = len(raw)
    boxes = raw.Description.map(split_form)
    data = pd.DataFrame(list(boxes.map(describe)), index=raw.index)
    data["text"] = boxes.map("\n".join)
    data["insider"] = data.text.str.contains(INSIDER)
    data["product"], data["created"] = raw["product"], raw.created
    data["system"] = raw.Description.str.split("\n").str[0].map(system)
    data["duplicate"] = raw.Resolution.eq("DUPLICATE")
    data["outcome"] = raw.Resolution.fillna("OPEN")
    data["fixed"] = raw.Resolution.eq("FIXED") & (raw.resolved - raw.created <= pd.Timedelta(days=365))
    data = data[data.words >= 5]
    counts["with at least five words"] = len(data)
    counts["insiders fixed, share"] = float(data.fixed[data.insider].mean())
    counts["everyone else fixed, share"] = float(data.fixed[~data.insider].mean())
    data = data[~data.insider]
    counts["not written by a project insider"] = len(data)
    counts["not a repeat of a known problem"] = int((~data.duplicate).sum())
    return data.sort_values("created").reset_index(drop=True), counts
