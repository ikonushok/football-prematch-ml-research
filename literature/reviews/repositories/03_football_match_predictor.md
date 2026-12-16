# football-match-predictor

## Назначение и зрелость

Модульная Python-система для national-team predictions: Elo, rolling form, Poisson/Dixon–Coles, tabular boosting, ensemble, CLI и FastAPI. Локально около 4.3 тыс. строк Python и восемь test files.

## Сильные стороны

- Главный invariant сформулирован явно: любой feature должен существовать до kickoff.
- Rolling features используют `shift(1)` внутри team chronology.
- FIFA rankings, odds и player snapshots присоединяются as-of.
- Prediction modes разделяют early prediction и confirmed-lineup режим.
- Есть временной split и walk-forward folds.
- Tests проверяют exclusion target columns, future rankings/odds/player snapshots, current-match rolling leakage и валидность Poisson probabilities.
- Optional sources деградируют без падения pipeline.

## Методологические ограничения

- Система ориентирована на сборные, а employer data, вероятно, клубные и multi-league.
- Walk-forward helper делит по календарным годам, тогда как тест требует точного frozen-model interval 01.03–31.05.2026.
- Наличие unit tests не доказывает качество на фактических данных; код не запускался по условию задачи.
- Features, созданные до split на полной таблице, безопасны только потому, что их внутренние реализации point-in-time; это нужно перепроверить для каждого нового source.

## Что переносить

- feature availability contract;
- `shift(1)` и as-of joins;
- leakage-focused unit-test design;
- graceful optional data handling;
- independent Poisson rates с derived markets только как дополнительным output.

## Решение для проекта

Статус: **лучший архитектурный reference для point-in-time pipeline**, но не источник готовых метрик и не код для прямого копирования.
