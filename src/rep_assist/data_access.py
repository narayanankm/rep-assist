import csv
import re
from functools import lru_cache
from langsmith import traceable

from rep_assist.settings import DATA_DIR


def read_csv(file_name):
    with open(DATA_DIR / file_name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


@lru_cache
def load_prescribers():
    return read_csv("prescribers.csv")


@lru_cache
def load_rx():
    rows = read_csv("rx_monthly.csv")
    for row in rows:
        row["trx"] = int(row["trx"])
    return rows


@lru_cache
def load_visits():
    rows = read_csv("crm_visits.csv")
    for row in rows:
        row["duration_min"] = int(row["duration_min"])
    return rows

def get_prescriber(prescriber_id):
    for doc in load_prescribers():
        if doc["prescriber_id"] == prescriber_id:
            return doc
    return None


def find_prescribers(text):
    words = set(re.findall(r"[a-z0-9']+", text.lower()))
    matches = []
    for doc in load_prescribers():
        last_name = doc["name"].split()[-1].lower()
        if last_name in words or doc["prescriber_id"].lower() in words:
            matches.append(doc)
    return matches


def rx_for(prescriber_id):
    return [r for r in load_rx() if r["prescriber_id"] == prescriber_id]


def visits_for(prescriber_id):
    visits = [v for v in load_visits() if v["prescriber_id"] == prescriber_id]
    return sorted(visits, key=lambda v: v["visit_date"])
def pfizer_share(rows, months):
    in_window = [r for r in rows if r["yyyymm"] in months]
    total = sum(r["trx"] for r in in_window)
    pfizer = sum(r["trx"] for r in in_window if r["company"] == "Pfizer")
    if total == 0:
        return 0.0
    return pfizer / total


def share_trend(rows):
    months = sorted({r["yyyymm"] for r in rows})
    first = pfizer_share(rows, months[:3])
    last = pfizer_share(rows, months[-3:])
    return first, last


@traceable(run_type="chain", name="classify_inclination")
def classify_inclination(first, last):
    if last >= 0.60:
        inclination = "Pfizer"
    elif last <= 0.40:
        inclination = "Competitor"
    else:
        inclination = "Neutral"

    change = last - first
    if change >= 0.10:
        trend = "warming to Pfizer"
    elif change <= -0.10:
        trend = "drifting to competitor"
    else:
        trend = "stable"
    return inclination, trend

if __name__ == "__main__":
    answer_key = {r["prescriber_id"]: r for r in read_csv("persona_answer_key.csv")}
    for doc in load_prescribers():
        pid = doc["prescriber_id"]
        first, last = share_trend(rx_for(pid))
        inclination, trend = classify_inclination(first, last)
        truth = answer_key[pid]["loyalty"]
        print(f"{pid} {first:4.0%} -> {last:4.0%}  {inclination:<10} {trend:<22} truth: {truth}")