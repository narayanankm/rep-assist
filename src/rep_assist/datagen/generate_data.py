import csv
import random
from datetime import date
from pathlib import Path

SEED = 42
DATA_DIR = Path("data")

MONTHS = [
    "202512", "202601", "202602", "202603", "202604", "202605",
    "202606", "202607", "202608", "202609", "202610", "202611",
]
MARKETS = {
    "Anticoagulant": {
        "pfizer_brand": "Eliquis",
        "competitor_brand": "Xarelto",
        "competitor_company": "Janssen",
        "volume_range": (40, 160),
    },
    "ATTR-CM": {
        "pfizer_brand": "Vyndamax",
        "competitor_brand": "Attruby",
        "competitor_company": "BridgeBio",
        "volume_range": (2, 15),
    },
}
STATES = {
    "CA": ["Los Angeles", "San Diego"],
    "TX": ["Houston", "Dallas"],
    "FL": ["Miami", "Tampa"],
    "NY": ["New York", "Buffalo"],
    "PA": ["Philadelphia", "Pittsburgh"],
    "IL": ["Chicago", "Springfield"],
    "OH": ["Columbus", "Cleveland"],
    "GA": ["Atlanta", "Savannah"],
    "NC": ["Charlotte", "Raleigh"],
    "MA": ["Boston", "Worcester"],
}

REPS = {
    "CA": "Maya Lopez", "TX": "Jordan Reed", "FL": "Priya Nair",
    "NY": "Sam Cohen", "PA": "Alex Kim", "IL": "Chris Novak",
    "OH": "Taylor Brooks", "GA": "Jamie Carter", "NC": "Riley Evans",
    "MA": "Morgan Walsh",
}

FIRST_NAMES = [
    "Anita", "Robert", "Wei", "Maria", "James", "Fatima", "David", "Susan",
    "Rahul", "Elena", "Michael", "Grace", "Omar", "Linda", "Kevin", "Aisha",
    "Thomas", "Mei", "Daniel", "Sofia",
]

LAST_NAMES = [
    "Sharma", "Mitchell", "Chen", "Gonzalez", "Whitaker", "Rahman", "Kowalski",
    "Bennett", "Iyer", "Petrova", "O'Brien", "Okafor", "Haddad", "Lindqvist",
    "Tanaka", "Abara", "Fischer", "Liang", "Morales", "Russo", "Novak",
    "Adeyemi", "Brennan", "Castillo", "Duval", "Eriksen", "Farouk", "Gupta",
    "Hughes", "Ito", "Jensen", "Kaplan", "Larsen", "Mendez", "Nakamura",
    "Ortega", "Patel", "Quinn", "Romano", "Schultz",
]

SPECIALTIES = ["Cardiology", "Interventional Cardiology", "Heart Failure"]
PRACTICE_WORDS = ["Heart Associates", "Cardiovascular Group", "Cardiology Clinic"]

LOYALTIES = [
    "pfizer_loyal", "competitor_loyal", "switching_to_pfizer",
    "switching_to_competitor", "split",
]
TEMPERAMENTS = ["rude", "passive", "enthusiastic"]

SHARE_PATH = {
    "pfizer_loyal": (0.70, 0.75),
    "competitor_loyal": (0.25, 0.22),
    "switching_to_pfizer": (0.30, 0.60),
    "switching_to_competitor": (0.65, 0.35),
    "split": (0.50, 0.50),
}

def make_prescribers(rng):
    last_names = rng.sample(LAST_NAMES, 40)
    prescribers = []
    truth = []
    for i, last in enumerate(last_names, start=1):
        state = rng.choice(list(STATES))
        city = rng.choice(STATES[state])
        prescriber_id = f"P{i:04d}"
        prescribers.append({
            "prescriber_id": prescriber_id,
            "name": f"Dr. {rng.choice(FIRST_NAMES)} {last}",
            "specialty": rng.choice(SPECIALTIES),
            "practice": f"{city} {rng.choice(PRACTICE_WORDS)}",
            "city": city,
            "state": state,
        })
        truth.append({
            "prescriber_id": prescriber_id,
            "loyalty": rng.choice(LOYALTIES),
            "temperament": rng.choice(TEMPERAMENTS),
        })
    return prescribers, truth

def pfizer_share(rng, loyalty, month_index):
    start, end = SHARE_PATH[loyalty]
    progress = month_index / (len(MONTHS) - 1)
    share = start + (end - start) * progress
    share += rng.gauss(0, 0.03)
    return min(max(share, 0.02), 0.98)

def make_rx(rng, prescribers, truth):
    rows = []
    for doc, secret in zip(prescribers, truth):
        for market, info in MARKETS.items():
            low, high = info["volume_range"]
            base_volume = rng.randint(low, high)
            for month_index, yyyymm in enumerate(MONTHS):
                total = max(0, round(base_volume * rng.gauss(1.0, 0.08)))
                share = pfizer_share(rng, secret["loyalty"], month_index)
                pfizer_trx = round(total * share)
                rows.append({
                    "yyyymm": yyyymm,
                    "prescriber_id": doc["prescriber_id"],
                    "market": market,
                    "brand": info["pfizer_brand"],
                    "company": "Pfizer",
                    "trx": pfizer_trx,
                })
                rows.append({
                    "yyyymm": yyyymm,
                    "prescriber_id": doc["prescriber_id"],
                    "market": market,
                    "brand": info["competitor_brand"],
                    "company": info["competitor_company"],
                    "trx": total - pfizer_trx,
                })
    return rows

OPENINGS = {
    "rude": [
        "Dr. {last} kept the visit to two minutes and said reps waste clinic time.",
        "Front desk said Dr. {last} was busy; got a short hallway moment and was told to get to the point.",
        "Dr. {last} interrupted the opening and said not to repeat the same slides as last time.",
        "Dr. {last} looked at the phone during most of the call and answered in one-word replies.",
        "Dr. {last} said bluntly that industry data is biased and walked off before the close.",
    ],
    "passive": [
        "Dr. {last} listened politely but asked no questions.",
        "Dr. {last} nodded along and said they would think about it.",
        "Quiet visit; Dr. {last} accepted the leave-behind without much comment.",
        "Dr. {last} agreed with most points but did not commit to anything.",
        "Dr. {last} said the info was fine and that they are happy with current practice.",
    ],
    "enthusiastic": [
        "Dr. {last} was welcoming and asked for the latest outcomes data.",
        "Great conversation; Dr. {last} shared two recent patient cases unprompted.",
        "Dr. {last} invited the rep back for a lunch-and-learn with the fellows.",
        "Dr. {last} asked detailed questions and wanted the full study reference.",
        "Dr. {last} said they enjoy these updates and asked about upcoming congress data.",
    ],
}

PRODUCT_LINES = {
    "pfizer_loyal": [
        "Uses {pfizer} as first choice for most patients and is comfortable with it.",
        "Said {pfizer} is the default in the practice protocol.",
        "Confirmed {pfizer} remains the go-to; no plans to change.",
    ],
    "competitor_loyal": [
        "Prefers {competitor}; said once-daily dosing is easier for patients.",
        "Said most patients are on {competitor} and switching is not worth the effort.",
        "Has used {competitor} for years and sees no reason to move.",
    ],
    "switching_to_pfizer": [
        "Mentioned moving more new patients to {pfizer} this year.",
        "Said recent experience with {pfizer} has been better than expected.",
        "Has started choosing {pfizer} over {competitor} for new starts.",
    ],
    "switching_to_competitor": [
        "Said a few patients were moved from {pfizer} to {competitor} recently.",
        "Hospital formulary now lists {competitor} first; {pfizer} use is slipping.",
        "Was impressed by the {competitor} rep's new data and is trying it more.",
    ],
    "split": [
        "Uses {pfizer} and {competitor} about equally, depending on the patient.",
        "Said there is not much difference between {pfizer} and {competitor}.",
        "Picks between {pfizer} and {competitor} mostly on insurance coverage.",
    ],
}

OBJECTIONS = {
    "Anticoagulant": [
        "Concern about twice-daily dosing and adherence.",
        "Raised bleeding risk in elderly patients.",
        "Asked about copay cost for Medicare patients.",
        "Wants clearer renal dosing guidance.",
    ],
    "ATTR-CM": [
        "Asked how to identify more ATTR-CM patients earlier.",
        "Raised cost and prior authorization burden.",
        "Wants head-to-head data versus the newer competitor.",
        "Unsure how long before patients see benefit.",
    ],
}

NEXT_STEPS = [
    "Follow up with the latest dosing guide.",
    "Bring copay card information next visit.",
    "Schedule a lunch-and-learn for the practice.",
    "Send the requested study reference via approved email.",
    "Check formulary status with the hospital pharmacy.",
    "No follow-up requested.",
]

CHANNELS = ["In-person", "In-person", "In-person", "Lunch", "Virtual", "Phone"]

DURATION_RANGE = {
    "rude": (2, 5),
    "passive": (5, 10),
    "enthusiastic": (10, 25),
}
def write_note(rng, last, secret, market):
    info = MARKETS[market]
    opening = rng.choice(OPENINGS[secret["temperament"]]).format(last=last)
    product = rng.choice(PRODUCT_LINES[secret["loyalty"]]).format(
        pfizer=info["pfizer_brand"], competitor=info["competitor_brand"]
    )
    objection = rng.choice(OBJECTIONS[market])
    return f"{opening} {product} {objection}"

def make_crm(rng, prescribers, truth):
    visits = []
    for doc, secret in zip(prescribers, truth):
        last = doc["name"].split()[-1]
        months = sorted(rng.sample(MONTHS, rng.randint(4, 8)))
        for yyyymm in months:
            market = rng.choice(list(MARKETS))
            low, high = DURATION_RANGE[secret["temperament"]]
            visit_day = date(int(yyyymm[:4]), int(yyyymm[4:]), rng.randint(1, 28))
            visits.append({
                "visit_id": f"V{len(visits) + 1:05d}",
                "prescriber_id": doc["prescriber_id"],
                "visit_date": visit_day.isoformat(),
                "rep_name": REPS[doc["state"]],
                "channel": rng.choice(CHANNELS),
                "product_discussed": MARKETS[market]["pfizer_brand"],
                "duration_min": rng.randint(low, high),
                "notes": write_note(rng, last, secret, market),
                "next_step": rng.choice(NEXT_STEPS),
            })
    return visits

def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows):>5} rows to {path}")
    return

def main():
    rng = random.Random(SEED)
    DATA_DIR.mkdir(exist_ok=True)

    prescribers, truth = make_prescribers(rng)
    rx_rows = make_rx(rng, prescribers, truth)
    visits = make_crm(rng, prescribers, truth)

    write_csv(DATA_DIR / "prescribers.csv", prescribers)
    write_csv(DATA_DIR / "rx_monthly.csv", rx_rows)
    write_csv(DATA_DIR / "crm_visits.csv", visits)
    write_csv(DATA_DIR / "persona_answer_key.csv", truth)


if __name__ == "__main__":
    main()