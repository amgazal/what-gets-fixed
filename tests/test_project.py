"""These use made-up reports, so they need no download."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from model import CHECKLIST, ESSENTIALS, by_essentials, features, models  # noqa: E402
from reports import FORM, RULES, describe, load, split_form, system, without_checklist  # noqa: E402

FORMTEXT = "User Agent: Mozilla/5.0 (Windows NT 10.0; Win64; x64) Firefox/90.0\n\nSteps to reproduce:\n\n{}\n\n\nActual results:\n\n{}\n\n\nExpected results:\n\n{}\n"


def test_the_form_is_split_into_what_the_person_typed():
    assert split_form(FORMTEXT.format("Open a page", "Nothing", "The page")) == ("Open a page", "Nothing", "The page")
    assert split_form("a plain report") == ("", "", "")
    assert FORM.search("steps to reproduce: x")
    assert system("Mozilla/5.0 (Android 11; Mobile)") == "Android"


@pytest.mark.parametrize("item, yes, no", [
    ("steps", "1. Open Firefox\n2. Press Ctrl+T", "I opened version 2. It broke."),
    ("steps", "- Open settings\n- Click Sync", "well-known problem - it is slow"),
    ("started", "This began after updating to 91", "I will update you later"),
    ("started", "It used to work", "I used the menu"),
    ("example", "See https://example.org/page", "See the example page"),
    ("error", 'It says "cannot connect"', "It does not say why"),
    ("error", "SEC_ERROR_UNKNOWN_ISSUER", "I made an honest mistake"),
    ("picture", "A screenshot is attached", "I can see it on my screen"),
    ("comparison", "It works in Chrome", "The chrome trim on my laptop"),
    ("tried", "Same in safe mode", "Safe Mode: false"),
    ("tried", "I reinstalled it", "I installed it"),
    ("always", "It happens every time", "I set the zoom to 100%"),
    ("sometimes", "It sometimes freezes", "It freezes"),
    ("polite", "Please help", "I am pleased"),
    ("upset", "This is ridiculous", "This is slow"),
])
def test_each_rule_finds_what_it_should_and_nothing_else(item, yes, no):
    assert describe((yes, "", ""))[item]
    assert not describe((no, "", ""))[item]


def test_topics_are_not_measured_from_the_checklist_words():
    left = without_checklist("After updating, see https://example.org for a screenshot of the toolbar")
    assert "toolbar" in left and not any(describe((left, "", ""))[item] for item in ESSENTIALS)


def raw(number, created, resolved, resolution, text):
    return {"Summary": "x", "Issue id": number, "Status": "", "Priority": "", "Resolution": resolution,
            "Created": created, "Resolved": resolved, "Description": text}


def test_only_people_asking_for_help_are_counted_and_everyone_gets_a_year(tmp_path):
    words = FORMTEXT.format("Open the settings page and click", "Nothing at all", "A window")
    rows = [
        raw(1, "2020-02-01", "2020-05-01", "FIXED", words),
        raw(2, "2020-02-01", "2022-05-01", "FIXED", words),          # fixed, but not within a year
        raw(3, "2020-02-01", None, None, words),
        raw(4, "2024-12-01", "2024-12-20", "FIXED", words),          # too recent to have had a year
        raw(5, "2020-02-01", "2020-02-02", "FIXED", "Add a test"),   # a developer's own note
        raw(6, "2020-02-01", "2020-02-02", "FIXED", FORMTEXT.format("See searchfox for the unused code in it", "x", "y")),
        raw(7, "2020-02-01", "2020-02-02", "DUPLICATE", words),
    ]
    for folder, name, part in (("firefox", "Firefox_bugs.csv.zip", rows), ("thunderbird", "Thunderbird_bugs.csv", rows[:1])):
        (tmp_path / folder).mkdir()
        pd.DataFrame(part).to_csv(tmp_path / folder / name, index=False)
    data, counts = load(tmp_path)
    assert data.fixed.tolist().count(True) == 1 and len(data) == 4 and data.duplicate.sum() == 1
    assert counts["not a repeat of a known problem"] == 3


def made_up(n, strength, seed=0):
    rng = np.random.default_rng(seed)
    data = pd.DataFrame({name: rng.random(n) < .3 for name in CHECKLIST})
    data["words"], data["product"], data["system"], data["year"] = rng.integers(10, 300, n), rng.choice(["A", "B"], n), "Windows", rng.integers(2020, 2023, n)
    topic = rng.normal(size=(n, 3))
    odds = -2 + strength * data[ESSENTIALS].sum(axis=1) + topic[:, 0]
    data["fixed"] = rng.random(n) < 1 / (1 + np.exp(-odds))
    return data, topic


def test_the_main_estimate_recovers_a_known_answer():
    data, topic = made_up(20000, .4)
    *rates, each = by_essentials(data, topic)
    assert each == pytest.approx(np.exp(.4), rel=.06) and rates == sorted(rates)
    data, topic = made_up(20000, 0)
    assert by_essentials(data, topic)[4] == pytest.approx(1, abs=.05)


def test_no_model_can_see_the_outcome():
    data, _ = made_up(400, .4)
    data["text"] = "words about a toolbar"
    data["text"] += [f" item{i % 7}" for i in range(400)]
    data = pd.concat([data, features(data)[["length", "length2"]]], axis=1)
    blind = data.drop(columns="fixed")
    for name, model in models().items():
        assert len(model.fit(blind, data.fixed).predict_proba(blind)) == 400, name


def test_the_rules_file_is_valid_and_complete():
    assert set(RULES) == set(CHECKLIST) == set(json.loads((ROOT / "src/rules.json").read_text()))
