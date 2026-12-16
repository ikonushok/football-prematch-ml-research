# socceraction

## Назначение и зрелость

Актуальная библиотека для унификации event streams и valuation действий через SPADL, Atomic-SPADL, VAEP и xT. Поддерживает StatsBomb, Opta, Wyscout, Stats Perform и WhoScored. Локально 76 Python-файлов, около 13.4 тыс. строк и 38 test files.

## Сильные стороны

- typed/tabular schemas для competitions, games, teams, players, events и actions;
- vendor-specific loaders с unified data model;
- Wyscout public loader;
- deterministic conversion в SPADL;
- VAEP labels/features/formula разделены;
- xT и Atomic-VAEP;
- tests на data parsers, SPADL conversion, xT и VAEP.

## Применимость

Если employer feeds удаётся привести к event schema, архитектура `raw feed -> normalized events -> actions -> historical aggregates` является хорошим образцом. Однако создавать полный SPADL converter в недельном тестовом задании стоит только при доказанном выигрыше над простыми event counts.

## Ограничения

- Vendor adapters не декодируют неизвестные `event1/event2/...` автоматически.
- Action valuation обучается на within-match future labels и не является prematch model.
- Полная dependency chain может быть избыточной для финального notebook.

## Решение для проекта

Статус: **предпочтительный structural reference для event normalization; optional research branch**.
