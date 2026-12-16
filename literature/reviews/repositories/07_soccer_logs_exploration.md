# soccer_logs_exploration

## Назначение

Tutorial по публичным Wyscout events: structure, frequency, spatial distributions, intra-match evolution, invasion/acceleration indices, passing networks, flow centrality и PlayeRank. Локально около 1 016 строк Python, два notebooks, tests отсутствуют.

## Сходство с mapping-match-events-in-Python

README, `utils.py`, `metrics.py` и большая часть plotting logic почти полностью перекрываются с `mapping-match-events-in-Python`. Отличие — дополнительная visualisation invasion/acceleration indices и второй notebook. Это не независимое подтверждение метода, а дублирующий snapshot одной tutorial-линии.

## Применимость

Полезен для понимания того, как из raw events строятся interpretable sequences и team-style aggregates. Для employer feeds следует применять сам принцип анализа, а не копировать vendor-specific event predicates.

## Ограничения

- Нет package boundary, tests и reproducible experiment protocol.
- Основной фокус — descriptive analytics, не prematch count forecasting.
- Event aggregates должны быть strictly lagged.

## Решение для проекта

Статус: **вторичный reference; не считать отдельным независимым методом**.
