# Предварительный словарь данных

Этот словарь фиксирует только поля, прямо названные в тестовом задании, и канонические поля, которые потребуются реализации. Физические названия, типы и nullable constraints должны быть заменены после чтения оригинальных Parquet. Неизвестные поля не выдумываются.

## 1. Таблицы задания

| Таблица | Известное назначение | Известные/ожидаемые сущности | Статус схемы |
|---|---|---|---|
| `core_matches` | матчи, на которых оценивается решение | match ID, kickoff, league, season, round, teams, 4 результата | файл отсутствует |
| `open_matches` | все матчи команд core, core является подмножеством | результаты и статистика открытых источников при наличии | файл отсутствует |
| `feed1_events` | закодированная лента событий | `match_id`, неизвестные event codes и event attributes | файл отсутствует |
| `feed2_events` | закодированная лента событий | то же, возможна иная ontology/coverage | файл отсутствует |
| `feed3_events` | закодированная лента событий | то же, возможна иная ontology/coverage | файл отсутствует |

Общее известное поле: `match_id` одинаково связывает все пять файлов.

## 2. Каноническая match schema

| Каноническое поле | Роль | Ожидаемый тип | Доступность | Примечание |
|---|---|---|---|---|
| `match_id` | ключ/output | проверить по файлу | до kickoff | нельзя менять dtype в output |
| `kickoff_time` | temporal cutoff | timezone-aware datetime предпочтительно | до kickoff | физическое имя неизвестно |
| `league_id` | context/grouping | category/string/int | до kickoff | физическое имя неизвестно |
| `season_id` | context | category/string/int | до kickoff | границы сезона проверить |
| `round_id` | context | category/string/int | до kickoff | может отсутствовать/быть неполным |
| `home_team_id` | entity | category/string/int | до kickoff | physical identity audit required |
| `away_team_id` | entity | category/string/int | до kickoff | physical identity audit required |
| `home_goals` | target | nonnegative integer | только после матча | 90 минут + stoppage, без ET/penalties |
| `away_goals` | target | nonnegative integer | только после матча | то же |
| `home_corners` | target | nonnegative integer | только после матча | основное время |
| `away_corners` | target | nonnegative integer | только после матча | основное время |

## 3. Каноническая event schema

Фактическое наличие полей не предполагается заранее.

| Каноническое поле | Назначение | Правило |
|---|---|---|
| `match_id` | связь с матчем | обязателен по заданию |
| `feed_id` | источник 1/2/3 | добавляется из имени файла |
| `event_code` | исходный `eventN` | сохраняется без выдуманной семантики |
| `event_time` | порядок внутри матча | определить из фактической схемы |
| `team_side/team_id` | принадлежность | использовать только если надёжно декодируется |
| `period` | тайм/период | проверить включение ET/penalty events |
| `ingested_at` | время доступности | использовать, если существует |

## 4. Обязательный schema audit после получения файлов

Для каждой таблицы без изменения данных фиксируются:

- абсолютный путь, размер, SHA-256;
- число строк/колонок;
- названия и physical dtypes;
- null rate и distinct count;
- min/max kickoff и timezone;
- уникальность `match_id` в матчевых таблицах;
- foreign-key coverage feeds -> matches;
- пересечение/равенство `core_matches.match_id` и subset `open_matches`;
- диапазоны четырёх targets и доля missing;
- сортировка и дубликаты событий;
- coverage feeds по league/season/time;
- семантика 90 минут против extra time.

Проверка должна анализировать только employer files. Файлы чужих репозиториев не входят в schema audit.

## 5. Output schema

| Поле | Требование |
|---|---|
| `match_id` | ровно один раз для каждого spring core match; исходный dtype |
| `home_goals` | finite nonnegative numeric expectation |
| `away_goals` | finite nonnegative numeric expectation |
| `home_corners` | finite nonnegative numeric expectation |
| `away_corners` | finite nonnegative numeric expectation |

Имя файла: `predictions_spring.parquet`.
