# mapping-match-events-in-Python

## Назначение

Учебный tutorial для публичного Wyscout dataset Pappalardo et al.: загрузка JSON, visualisation, event frequency, spatial maps, passing networks, flow centrality и invasion index. Около 959 строк Python, один notebook, tests отсутствуют.

## Полезные компоненты

- predicates для pass, accurate pass, shot, duel, touch, penalty и interruption;
- event tags decoding;
- reconstruction play actions;
- pitch coordinate visualisation;
- time-window and network aggregates.

## Применимость

Код полезен как справочник при reverse engineering закодированных employer feeds: можно воспроизвести аналогичный анализ частот, контекста и последовательностей. Прямое mapping `event1 -> Wyscout pass` недопустимо без доказательства — employer feeds могут иметь другую ontology.

## Ограничения

- Tutorial, а не library.
- Нет tests, schemas и point-in-time pipeline.
- Внутриматчевые metrics допустимы только как история прошлых матчей.
- Download logic и hard-coded paths не подходят для финального notebook.

## Решение для проекта

Статус: **использовать как методический шаблон EDA событий, не как зависимость**.
