# Реестр исследовательских источников

Дата проверки: 16 декабря 2026 года.

## 1. Научные публикации

Проверка включала наличие файла, PDF-сигнатуру, SHA-256 и извлечение текстового слоя через Poppler. Она не заменяет библиографическую экспертизу издателя.

| № | Локальный файл | Страниц по `pdfinfo` | Текстовый слой | SHA-256 | Роль в исследовании |
|---:|---|---:|---|---|---|
| 1 | `01_Yip_2024_Compound_Poisson_Corners.pdf` | 29 | 7 838 слов | `e0d15c23644b45521acbacc7d5376545bac1a71a21ab63b76b99b563d61b08a5` | распределения угловых, сверхдисперсия, NB/compound Poisson |
| 2 | `02_Hubacek_2019_Gradient_Boosted_Trees.pdf` | 19 | 7 478 слов | `1d5bf701d4b68f953661e708fe3f37c86f63debb8e3bd86a20b7914024bcd510` | рейтинги, GBDT, multi-league pooling |
| 3 | `03_Yeung_2024_Soccer_Match_Prediction.pdf` | 22 | 8 625 слов | `575f845a611de50133368188ebaecacfb920553ea6fe63d8a7a3fb1416d49e18` | сравнение простых рейтингов, boosting и deep learning |
| 4 | `04_Dixon_Coles_1997_Football_Scores.pdf` | 16 | отсутствует, скан | `aa4676d6b71aec0ff5914f52403e193c3fa5414c194acec1e97901bd429321e3` | attack/defence Poisson, decay, low-score correction |
| 5 | `05_Koopman_Lit_Dynamic_Bivariate_Poisson.pdf` | 32 | 14 013 слов | `587d7aad05960194fc08d3a64b608b45f1a105f8a15369b74c456300f9c54c4a` | динамические силы команд и совместная модель голов |
| 6 | `06_Koopman_Lit_Score_Driven_Models.pdf` | 42 | 16 029 слов | `f1a262cb6b9b77f81c0a9809d542c34feb5c9ce8d852986a23c940a9a1a9fe0e` | score-driven online state, быстрые динамические модели |
| 7 | `07_Pappalardo_2019_Soccer_Event_Data.pdf` | 15 | 7 141 слово | `ebeaf2a3a18a4c55877b6dd7f36a694d481e79522aa6929d27779d75788aa4b5` | event ontology, структура и контроль качества событий |

Индивидуальные обзоры находятся в `literature/reviews/papers/`. Числа в обзорах помечены как результаты авторов, а не результаты текущего проекта.

## 2. Открытые репозитории

Анализ был статическим: README, структура, feature engineering, splits, модели, тесты и потенциальные утечки. Код и данные не запускались.

| Репозиторий | Основная ценность | Главный риск | Решение |
|---|---|---|---|
| `The-2023-Soccer-Prediction-Challenge` | Elo/Poisson как учебный пример | явная утечка test в train и агрегации по всей истории | только антипример |
| `atomic-spadl` | SPADL/VAEP/xT и event normalization | устаревший snapshot, нет tests | методический источник |
| `football-match-predictor` | point-in-time contracts, `shift(1)`, as-of joins, leakage tests | домен сборных, иной evaluation protocol | лучший архитектурный reference |
| `futbol_corners_forecast` | corner feature families | future H2H и global preprocessing leakage | идеи признаков после перепроектирования |
| `mapping-match-events-in-Python` | predicates и анализ event sequences | tutorial, vendor-specific mapping | шаблон EDA событий |
| `penaltyblog` | зрелые count models, ratings, de-margin | тяжёлая зависимость, не решает feature timing | reference equations/API |
| `soccer_logs_exploration` | descriptive event analytics | почти дубликат tutorial-линии | вторичный источник |
| `socceraction` | typed schemas, SPADL, VAEP, xT, tests | не декодирует неизвестные коды автоматически | structural reference |
| `sport-prediction` | честный corners walk-forward, paired bootstrap | weekly refit нарушает spring freeze | ключевой evaluation reference |
| `tikaml` | two-regressor Poisson, ablation harness | метрики не воспроизведены, нет tests, leakage risk | research reference |

Индивидуальные обзоры находятся в `literature/reviews/repositories/`.

## 3. Оригинальные источники работодателя — получены

Пути относительно корня. Значения из первичного аудита, повторно сверены в выполненном EDA v2.

| Файл | Байты | Строки | Колонки | Row groups | SHA-256 |
|---|---:|---:|---:|---:|---|
| `README_RU.md` | 3683 | — | — | — | `b81f2ea57763ed57a01be1b6e2eca930aeaf44c2678578e43e392ec378263d60` |
| `notebooks/take_home.ipynb` | 5261 | — | — | — | `2404f8d2f74128d02f0fe356f66ec87d5754f9fe6c7194d0afc700db61421d6d` |
| `data/core_matches.parquet` | 1806690 | 71,724 | 16 | 1 | `b29d54ec78b8ebc6514892ec562ca21e0bc45aef663bbe14f885f36509fa970a` |
| `data/open_matches.parquet` | 17528690 | 304,330 | 81 | 1 | `6a73b71c735d6938ab7fc8bbb28d19c60c0d1fb3042ca40836956bfc7707d6ee` |
| `data/feed1_events.parquet` | 1385447886 | 233,320,008 | 9 | 127 | `ea26ecef7840e5ed26bb8a20b6fbdb4b7179f135bd6ba849bb28b8b2864c3e8d` |
| `data/feed2_events.parquet` | 585117745 | 81,784,014 | 9 | 46 | `2ac78365b394175ca3ae39981c29d21c46093727c00d507050f92f9143f24345` |
| `data/feed3_events.parquet` | 100103318 | 13,315,101 | 9 | 12 | `bbb5ed7dfc2b8e18f0d99cef14dcf9f6875e2ddac10e1ecdfb981e383af7c26e` |

Артефакт доказательства: `data_audit_v2(2).ipynb` (вне канонического `notebooks/`), SHA-256 `31f2d32ebdbbbfa71f5d4d1abab5055686dfb5465536066b73da883003dfd984`. Сохранённые outputs: 18 исполненных кодовых ячеек, 26 PNG-графиков, 14 PASS диагностик, FULL scan 328 419 123 событий/185 row groups, 187,1 с. Реальные Parquet в текущий чат не переданы; проверка результатов по сохранённому исполнению, не независимый повторный запуск.

## 4. Правило доказательности

В документации используются три уровня утверждений:

1. **Факт задания** — прямо указан в `docs/test_assignment.md`.
2. **Результат источника** — сообщён авторами статьи или репозитория и снабжён ссылкой; он не считается воспроизведённым.
3. **Гипотеза проекта** — предложение для будущей temporal validation; собственные метрики не указываются до запуска зарегистрированного эксперимента.
