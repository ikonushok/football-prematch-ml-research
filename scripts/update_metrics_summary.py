"""Refresh the unified experiment table from the registered metrics."""
import csv
import json
from math import fsum, isfinite
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
summary = ROOT / "experiments/metrics_summary.md"
with (ROOT / "experiments/experiment_log.csv").open(newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
ids = [row["experiment_id"] for row in rows]
if len(ids) != len(set(ids)):
    raise ValueError("Duplicate experiment IDs in experiment_log.csv")

start, end = "<!-- experiments-table-start -->", "<!-- experiments-table-end -->"
metrics = ["mae_home_goals", "mae_away_goals", "mae_home_corners", "mae_away_corners",
           "poisson_dev_home_goals", "poisson_dev_away_goals", "poisson_dev_home_corners",
           "poisson_dev_away_corners", "mae_total_goals", "mae_total_corners"]
labels = ["MAE: голы хозяев", "MAE: голы гостей", "MAE: угловые хозяев", "MAE: угловые гостей",
          "Девианс: голы хозяев", "Девианс: голы гостей", "Девианс: угловые хозяев",
          "Девианс: угловые гостей", "MAE: всего голов", "MAE: всего угловых"]
statuses = {"partial": "частично", "invalid": "проверка недействительна", "completed": "завершён", "rejected": "отклонён", "failed": "ошибка",
            "blocked_source": "источник заблокирован"}

def escape(value):
    return str(value).replace("|", "\\|").replace("\n", " ")

# R04 was adopted retroactively when the minimum-gain threshold was retired.
reference = next(row for row in rows if row["experiment_id"] == "R04")
variant = "full_plus_all"
superseded = {"E019","E020","E021","E022","R05","R06","R07","R08","R09","R10","R11","R11B","E029"}
paired = {}
for row in rows[rows.index(reference)+1:]:
    if row["experiment_id"] in superseded or row["status"] not in ("completed", "partial"):
        continue
    if not all(row.get(k) for k in metrics) or row["validation_folds"] != "F1-F3":
        continue
    if row["baseline_id"] != f"{reference['experiment_id']}.{variant}":
        continue
    result = json.loads((ROOT / row["artifact"]).read_text())
    winner = result["winner"]
    score = result["bootstrap"][winner][0]["score"]
    paired[row["experiment_id"]] = f"{100*(1-score):+.6f}% к {reference['experiment_id']}"
    if row["status"] == "completed" and score < 1 and winner != "replay":
        reference, variant = row, winner
leader = reference["experiment_id"]


def quarterly(row):
    eid = row["experiment_id"]
    if not (eid.startswith(("V3", "V4", "V5")) or eid == "R11C") or row["validation_folds"] != "F1-F3":
        return None
    data = json.loads((ROOT / row["artifact"]).read_text())
    if not data.get("winner"):
        return None
    return [fold[data["winner"]] for _, fold in sorted(data["metrics"].items())]


leader_folds = quarterly(reference)


def gain(row):
    if not all(row.get(k) for k in metrics):
        return None
    current = quarterly(row)
    if current and leader_folds:
        assert len(current) == len(leader_folds) == 3
        ratios = []
        for candidate, base in zip(current, leader_folds):
            assert candidate.keys() == base.keys()
            for metric, loss in base.items():
                assert candidate[metric]["ids_sha256"] == loss["ids_sha256"]
                ratios.append(candidate[metric]["value"] / loss["value"])
    else:
        ratios = [float(row[k]) / float(reference[k]) for k in metrics]
    if not all(isfinite(x) and x >= 0 for x in ratios):
        raise ValueError(f"Invalid losses for {row['experiment_id']}")
    # Zero is the leader; increasingly negative values mean worsening metrics.
    return 100 * (1 - fsum(ratios) / len(ratios))


ranked = [(row, gain(row)) for row in rows]
# Main table: only rows with comparable F1-F3 metrics, sorted by descending
# gain vs the current leader with the leader pinned first. Registrations
# without metrics (audits, protocols, blocked sources, decisions, failures)
# move to a compact secondary table below.
metric_rows = [(row, g) for row, g in ranked if g is not None]
plain_rows = [row for row, g in ranked if g is None]
metric_rows.sort(key=lambda pair: pair[1], reverse=True)
for i, (row, _) in enumerate(metric_rows):
    if row["experiment_id"] == leader:
        metric_rows.insert(0, metric_rows.pop(i))
        break
lines = [start, f"**Лидер F1–F3 при +3 ч — {leader} `{variant}`.**", "",
         "Сравнение предиктивных метрик на фолдах F1–F3. Регистрации без метрик",
         "(воспроизводимость, аудиты, протоколы, блокировки, решения) — во второй таблице ниже.", "",
         f"| Эксперимент | К лидеру {leader}, % | Парный выигрыш к лидеру на момент запуска | Статус при регистрации | Набор признаков / параметры | " + " | ".join(labels) + " | Время, с | Артефакт |",
         "|---|---:|---|---|---|" + "---:|" * 11 + "---|"]
for row, improvement in metric_rows:
    display = f"{improvement:.6f}"
    eid = row["experiment_id"]
    status = statuses.get(row["status"], row["status"])
    if status == "not_applicable_no_independent_holdout":
        status = "нет независимой выборки"
    if eid in superseded:
        status = "архив · время событий"
    artifact = row.get("artifact", "")
    link = f"[результат]({artifact.removeprefix('experiments/')})" if artifact else "—"
    vals = [f"{float(row[k]):.4f}" if row.get(k) else "—" for k in metrics]
    description = row.get("feature_set") or "—"
    if row.get("hyperparameters") and eid != "E000":
        description += "; " + row["hyperparameters"]
    lines.append("| " + " | ".join([escape(eid), display, paired.get(eid, "—"), escape(status), escape(description),
                                     *vals, (f"{float(row['runtime_seconds']):.3f}" if row.get("runtime_seconds") else "—"), link]) + " |")
lines += ["", "### Регистрации без метрик F1–F3", "",
          "Воспроизводимость, аудиты доступности, протоколы, заблокированные источники,",
          "решения о выпуске и failed-запуски. Метрики по контракту не измерялись.", "",
          "| Эксперимент | Статус | Назначение | Время, с | Артефакт |", "|---|---|---|---:|---|"]
for row in plain_rows:
    eid = row["experiment_id"]
    status = statuses.get(row["status"], row["status"])
    if status == "not_applicable_no_independent_holdout":
        status = "нет независимой выборки"
    if eid in superseded:
        status = "архив · время событий"
    artifact = row.get("artifact", "")
    link = f"[результат]({artifact.removeprefix('experiments/')})" if artifact else "—"
    description = row.get("feature_set") or "—"
    lines.append("| " + " | ".join([escape(eid), escape(status), escape(description),
                                     (f"{float(row['runtime_seconds']):.3f}" if row.get("runtime_seconds") else "—"),
                                     link]) + " |")
lines.append(end)
block = "\n".join(lines)
text = summary.read_text()
a, b = text.index(start), text.index(end) + len(end)
summary.write_text(text[:a] + block + text[b:])
print("Metrics summary updated")
