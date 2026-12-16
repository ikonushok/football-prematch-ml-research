# atomic-spadl

## Назначение

Старый research snapshot экосистемы `socceraction`: преобразование event streams в SPADL/Atomic-SPADL, построение VAEP features/labels и xT. Локально: 28 Python-файлов, 31 notebook, около 5 тыс. строк Python, тесты отсутствуют.

## Архитектура

- loaders/converters для Opta, StatsBomb и Wyscout;
- унификация событий в action table;
- разложение сложных действий на atomic actions;
- gamestate features по нескольким предыдущим действиям;
- labels “score/concede within next N actions”;
- action value как изменение scoring/conceding probability;
- xT как Markov value перемещения мяча.

## Применимость к тестовому заданию

Репозиторий полезен для понимания событий и построения исторических team-style profiles: доли passes/shots/duels, xT/VAEP aggregates, зоны и tempo. Он не является prematch predictor. Использование same-match events для прогноза этого же матча было бы прямой утечкой.

## Риски

- Python 3.6–3.8 era и устаревшие APIs.
- Нет локальных tests.
- Дублирование модулей `atomic/` и вложенного старого `socceraction/`.
- Некоторые notebooks исследовательские и не предназначены для production pipeline.

## Решение для проекта

Статус: **методологический источник для event decoding; не переносить код напрямую**. Если нужен production converter, предпочтительнее актуальный `socceraction`.
