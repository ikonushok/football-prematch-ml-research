"""Refresh the unified experiment table from the registered metrics."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
summary = ROOT / "experiments/metrics_summary.md"
with (ROOT / "experiments/experiment_log.csv").open(newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

start, end = "<!-- experiments-table-start -->", "<!-- experiments-table-end -->"
metrics = ["mae_home_goals", "mae_away_goals", "mae_home_corners", "mae_away_corners",
           "poisson_dev_home_goals", "poisson_dev_away_goals", "poisson_dev_home_corners",
           "poisson_dev_away_corners", "mae_total_goals", "mae_total_corners"]
labels = ["MAE: голы хозяев", "MAE: голы гостей", "MAE: угловые хозяев", "MAE: угловые гостей",
          "Девианс: голы хозяев", "Девианс: голы гостей", "Девианс: угловые хозяев",
          "Девианс: угловые гостей", "MAE: всего голов", "MAE: всего угловых"]
statuses = {"completed": "завершён", "rejected": "отклонён", "failed": "ошибка",
            "blocked_source": "источник заблокирован"}

def escape(value):
    return str(value).replace("|", "\\|").replace("\n", " ")

lines = [start, "| Эксперимент | Статус | Набор признаков / параметры | " + " | ".join(labels) + " | Время, с | Артефакт |",
         "|---|---|---|" + "---:|" * 11 + "---|"]
for row in rows:
    eid = row["experiment_id"]
    status = statuses.get(row["status"], row["status"])
    artifact = row.get("artifact", "")
    link = f"[результат]({artifact.removeprefix('experiments/')})" if artifact else "—"
    vals = [f"{float(row[k]):.4f}" if row.get(k) else "—" for k in metrics]
    description = row.get("feature_set") or "—"
    if row.get("hyperparameters") and eid != "E000":
        description += "; " + row["hyperparameters"]
    lines.append("| " + " | ".join([escape(eid), escape(status), escape(description),
                                     *vals, escape(row.get("runtime_seconds") or "—"), link]) + " |")
lines.append(end)
block = "\n".join(lines)
text = summary.read_text()
a, b = text.index(start), text.index(end) + len(end)
summary.write_text(text[:a] + block + text[b:])
print("Metrics summary updated")
