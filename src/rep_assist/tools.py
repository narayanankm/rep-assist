from langchain_core.tools import tool

from rep_assist.data_access import (
    load_prescribers,
    load_rx,
    pfizer_share,
    rx_for,
    share_trend,
    visits_for,
)
@tool
def lookup_prescriber_rx(prescriber_id: str) -> str:
    """Look up 12 months of prescription counts (TRx) for one cardiologist.

    Returns monthly TRx for each Pfizer brand and its competitor brand, plus the
    Pfizer share of prescriptions in the first 3 and the last 3 months.
    """
    rows = rx_for(prescriber_id)
    if not rows:
        return f"No prescription data found for {prescriber_id}."

    lines = []
    for market in sorted({r["market"] for r in rows}):
        lines.append(f"Market: {market}")
        market_rows = [r for r in rows if r["market"] == market]
        for month in sorted({r["yyyymm"] for r in market_rows}):
            month_rows = [r for r in market_rows if r["yyyymm"] == month]
            counts = ", ".join(f"{r['brand']} ({r['company']}) {r['trx']}" for r in month_rows)
            lines.append(f"  {month}: {counts}")

    first, last = share_trend(rows)
    lines.append(f"Pfizer share, first 3 months: {first:.0%}. Last 3 months: {last:.0%}.")
    return "\n".join(lines)
@tool
def get_crm_notes(prescriber_id: str, last_n: int = 5) -> str:
    """Get the most recent Pfizer CRM visit notes for one cardiologist.

    Each line has the visit date, channel, product discussed, visit length in
    minutes, the rep's notes and the agreed next step.
    """
    visits = visits_for(prescriber_id)[-last_n:]
    if not visits:
        return f"No CRM visits found for {prescriber_id}."

    lines = []
    for v in visits:
        lines.append(
            f"{v['visit_date']} | {v['channel']} | {v['product_discussed']} | "
            f"{v['duration_min']} min | {v['notes']} | Next step: {v['next_step']}"
        )
    return "\n".join(lines)

@tool
def get_state_benchmark(state: str) -> str:
    """Get the average Pfizer share of prescriptions across all cardiologists in a
    US state (two-letter code such as NC), over the last 3 months."""
    state = state.upper()
    ids = {d["prescriber_id"] for d in load_prescribers() if d["state"] == state}
    if not ids:
        return f"No cardiologists found in {state}."

    rows = [r for r in load_rx() if r["prescriber_id"] in ids]
    last_3 = sorted({r["yyyymm"] for r in rows})[-3:]
    share = pfizer_share(rows, last_3)
    return f"{len(ids)} cardiologists in {state}. Average Pfizer share, last 3 months: {share:.0%}."


TOOLS = [lookup_prescriber_rx, get_crm_notes, get_state_benchmark]