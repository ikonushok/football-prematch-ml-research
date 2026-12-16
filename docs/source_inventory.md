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

## 3. Источники, которых не хватает

| Источник | Ожидаемое назначение | Статус | Последствие |
|---|---|---|---|
| `README_RU.md` работодателя | точная схема и инструкции | отсутствует | нельзя сверить пользовательский пересказ с оригиналом |
| `take_home.ipynb` | baseline и декабрьская проверка | отсутствует | нельзя оценить baseline, split и контракт выполнения |
| 5 Parquet-файлов | schema/data audit и разработка | отсутствуют | нельзя подтвердить поля, временной охват и качество данных |

## 4. Правило доказательности

В документации используются три уровня утверждений:

1. **Факт задания** — прямо указан в `docs/test_assignment.md`.
2. **Результат источника** — сообщён авторами статьи или репозитория и снабжён ссылкой; он не считается воспроизведённым.
3. **Гипотеза проекта** — предложение для будущей temporal validation; собственные метрики не указываются до запуска зарегистрированного эксперимента.
