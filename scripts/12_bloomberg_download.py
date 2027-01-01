"""Collect the letter's BGN inputs into a new, private directory outside the repo."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CURRENCIES = ("AUD", "CAD", "CHF", "EUR", "GBP", "JPY", "NZD")
INVERSE = {"CAD", "CHF", "JPY"}
SPOT = {
    c: ("USD" + c if c in INVERSE else c + "USD") + " BGN Curncy"
    for c in CURRENCIES
}
TN = {c: c + "TN BGN Curncy" for c in CURRENCIES}
PARAMETERS = {
    "startDate": "19990101",
    "endDate": "20261231",
    "periodicitySelection": "DAILY",
    "periodicityAdjustment": "ACTUAL",
    "nonTradingDayFillOption": "ACTIVE_DAYS_ONLY",
    "nonTradingDayFillMethod": "NIL_VALUE",
}


def request(blp, session, symbols, fields, *, history):
    kind = "HistoricalDataRequest" if history else "ReferenceDataRequest"
    req = session.getService("//blp/refdata").createRequest(kind)
    for symbol in symbols:
        req.append("securities", symbol)
    for field in fields:
        req.append("fields", field)
    if history:
        for key, value in PARAMETERS.items():
            req.set(key, value)
    queue = blp.EventQueue()
    session.sendRequest(req, eventQueue=queue)
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        event = queue.nextEvent(30000)
        if event.eventType() == blp.Event.TIMEOUT:
            continue
        if event.eventType() == blp.Event.REQUEST_STATUS:
            raise RuntimeError(f"{kind} failed; check Desktop API access")
        for message in event:
            doc = message.toPy()
            if "responseError" in doc:
                raise RuntimeError(doc["responseError"])
            data = doc["securityData"]
            for item in ([data] if history else data):
                symbol = symbols[item["sequenceNumber"]]
                if item.get("securityError") or item.get("fieldExceptions"):
                    raise RuntimeError(f"{kind}: failed to retrieve {symbol} {fields}")
                yield symbol, item["fieldData"]
        if event.eventType() == blp.Event.RESPONSE:
            return
    raise TimeoutError(kind)


def collect(blp, session, dest: Path) -> None:
    dest = dest.resolve()
    if dest.is_relative_to(ROOT):
        raise ValueError("Choose a new private snapshot directory outside the repository")
    dest.mkdir(parents=True, exist_ok=False)
    metadata = {}
    groups = {"spot": SPOT, "tn": TN}
    for group, mapping in groups.items():
        symbols = list(mapping.values())
        fields = ["PRICING_SOURCE"] + (["FWD_SCALE"] if group == "tn" else [])
        for symbol, info in request(blp, session, symbols, fields, history=False):
            if "BGN" not in info.get("PRICING_SOURCE", "").upper():
                raise ValueError(f"Unverified pricing source: {symbol}")
            if group == "tn" and "FWD_SCALE" not in info:
                raise ValueError(f"Missing point scale: {symbol}")
            metadata[symbol] = info
        rows = [
            (symbol, row["date"], row.get("PX_LAST"))
            for symbol, observations in request(blp, session, symbols, ["PX_LAST"], history=True)
            for row in observations
        ]
        df = pd.DataFrame(rows, columns=["security", "date", "PX_LAST"])
        if not set(symbols) <= metadata.keys() or set(df.security) != set(symbols):
            raise ValueError(f"Incomplete {group} response")
        df["date"] = pd.to_datetime(df.date)
        df = df.set_index(["security", "date"]).sort_index()
        if not df.index.is_unique:
            raise ValueError(f"Duplicate {group} security and date")
        df.to_parquet(dest / f"raw_{group}.parquet")
    (dest / "reference.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    # Write the manifest last: an interrupted download is not a usable snapshot.
    manifest = {
        "utc": datetime.now(timezone.utc).isoformat(),
        "sdk": blp.version(),
        "parameters": PARAMETERS,
        "instruments": groups,
        "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in dest.iterdir()},
    }
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    try:
        import blpapi as blp
    except ImportError as exc:
        raise SystemExit("Bloomberg Desktop API required for download; see README.") from exc
    options = blp.SessionOptions()
    options.setServerHost("localhost")
    options.setServerPort(8194)
    options.setConnectTimeout(5000)
    session = blp.Session(options)
    try:
        if not session.start() or not session.openService("//blp/refdata"):
            raise RuntimeError("Bloomberg Desktop API unavailable; check Terminal login")
        collect(blp, session, args.destination)
    finally:
        session.stop()


if __name__ == "__main__":
    main()
