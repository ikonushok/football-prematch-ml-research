"""Check v4 evidence without assigning success from filenames or old runs."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def audit():
    with (ROOT / "experiments/experiment_log.csv").open() as file:
        rows = {row["experiment_id"]: row for row in csv.DictReader(file)}
    for key in ("V415", "V416", "V417", "V418"):
        row = rows[key]
        report = json.loads((ROOT / row["artifact"]).read_text())
        if report["status"] != row["status"] or row["status"] == "completed":
            raise ValueError(f"{key}: historical evidence cannot certify completion")
        print(key, row["status"], row["notes"])


if __name__ == "__main__":
    audit()
