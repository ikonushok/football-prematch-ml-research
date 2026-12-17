# Протокол временной валидации

## 1. Назначение

Протокол эмулирует проверку работодателя: модель обучена до начала evaluation interval, во время интервала её параметры не меняются, но состояния признаков обновляются результатами уже сыгранных матчей.

## 2. Временные области

На основе выполненного EDA зафиксированы три непересекающиеся области:

1. **Development history** — ранняя история для обучения и выбора ограниченного набора гиперпараметров.
2. **Rolling-origin validation folds** — не менее трёх последовательных окон, каждое длиной около трёх месяцев; каждое окно начинается после собственного cutoff.
3. **Locked December 2025 holdout** — пример проверки из notebook работодателя; не используется для tuning ни до, ни после просмотра target metrics.

Весна 2026 (01.03–31.05) полностью исключена из разработки и является неизвестным employer test.

Все границы UTC, правая исключена.

| Fold | T0 | T1 | Open kickoff < T0 (до availability gate) | Core eval | Валидные голы / угловые на сторону (EDA) |
|---|---|---|---:|---:|---:|
| F1 | 2025-03-01 | 2025-06-01 | 179867 | 11700 | 11699 / 11584 |
| F2 | 2025-06-01 | 2025-09-01 | 216366 | 6196 | 6195 / 6063 |
| F3 | 2025-09-01 | 2025-12-01 | 239662 | 11194 | 11194 / 11088 |
| H | 2025-12-01 | 2026-01-01 | не оценивать до lock | 2211 | закрыто |

Январь–февраль 2026 не участвуют в выборе моделей; допустимы для финального fit после lock и проверки доступности. Весенний cutoff: см. [test_assignment.md](test_assignment.md).

## 3. Fit/update protocol для одного fold

Для cutoff `T0`:

1. оставить для fit только матчи с `kickoff < T0` и `label_availability < T0` для соответствующего target;
2. построить vocabularies, imputers, scalers и clipping thresholds только на этой части;
3. обучить модель ровно один раз;
4. заморозить estimator и preprocessing;
5. инициализировать feature state только наблюдениями, доступными до `T0`;
6. пройти validation matches по kickoff;
7. для группы одинакового kickoff сначала получить все прогнозы;
8. обновлять state только по событиям доступности строго до следующего kickoff; нельзя автоматически обновлять state после группы;
9. ни разу не вызывать `.fit`, `.partial_fit` или hyperparameter search внутри окна.

## 4. Метрики работодателя

Для каждого target `j`:

```text
MAE_j = mean(abs(y_j - mu_j))
```

Poisson deviance на наблюдение:

```text
D_j = 2 * mean(y * log(y / mu) - (y - mu))
```

При `y=0` член `y*log(y/mu)` считается равным нулю. `mu` должен быть конечным и неотрицательным; для вычисления используется `max(mu, 1e-9)`, но факт клиппирования отдельно логируется.

Метрики сумм:

```text
MAE_total_goals   = MAE(y_home_goals + y_away_goals,
                        mu_home_goals + mu_away_goals)
MAE_total_corners = MAE(y_home_corners + y_away_corners,
                        mu_home_corners + mu_away_corners)
```

### 4.1. Фиксированные маски сравнения

Для side metric берём все core IDs данного fold с конечным, неотрицательным и целочисленным target; для total — пересечение двух side masks. Маски не зависят от кандидата. Предсказания должны быть конечными и неотрицательными для всех core IDs, даже если label отсутствует. Никакого исключения трудных матчей. Сохранять n и hash отсортированных IDs для каждой маски; проверять equality. E000 оригинальные восемь метрик (clip 0,01) отдельно от унифицированных десяти (epsilon 1e-9).

## 5. Дополнительная диагностика

- signed bias и mean prediction по target;
- metric по league, season, month и sample-size bucket;
- cold-start teams и promoted/new teams;
- coverage и missingness каждого feed;
- dispersion ratio на training data;
- paired per-match loss difference против baseline;
- block bootstrap по match date/round для interval разницы;
- runtime peak memory и число features.

Дополнительные показатели не заменяют official metrics.

## 6. Model selection

Функция выбора (предложенная и фиксируемая до первого сравнительного запуска): reference = E001 на тех же трёх folds и фиксированных масках. Для каждого fold среднее из 10 отношений `loss_candidate / loss_E001` (равный вес метрик); итог — среднее трёх fold scores (равный вес folds). Если reference loss нулевой, сравнение HOLD до заранее согласованного правила; не менять после просмотра результатов. Меньше — лучше. Кандидат принимается, если score < 1 минимум на двух из трёх folds, общий score < 1 и ни одна метрика в отдельном fold не хуже reference более чем на 5%. Среди допущенных — минимальный score; при равенстве с точностью 1e-6 выбрать более простой/быстрый. Если никто не проходит — E001. Эти пороги являются проектным решением, не требованиями работодателя.

E000 воспроизводится как оригинальная контрольная точка с известным timing risk, не как leakage-safe reference. Его декабрьские метрики сохраняются в отдельном `experiments/results/E000/holdout_private/`; до lock читать только `run_status.json` без метрик. Это организационная, не криптографическая изоляция. После lock можно раскрыть E000 и один раз проверить выбранного кандидата на декабре; не менять tuning по этому результату.

Кандидат допускается на locked holdout, если:

- проходит leakage audit;
- predictions конечны и неотрицательны;
- показал improvement в большинстве folds;
- не имеет одной доминирующей деградации;
- estimated full-run runtime имеет минимум двукратный запас к 6 часам.

После locked holdout допускается только исправление доказанной ошибки реализации. Не проводить повторный выбор по декабрю. Любое изменение модели требует нового experiment ID и делает прежний holdout development data; тогда нужен новый закрытый holdout.

## 7. Output validation

Перед сохранением `predictions_spring.parquet` проверяются:

- точный набор колонок: `match_id`, `home_goals`, `away_goals`, `home_corners`, `away_corners`;
- одна строка на каждый `core_matches.match_id`;
- отсутствие лишних и дублирующихся IDs;
- сохранение требуемого типа `match_id`;
- четыре predictions numeric, finite, nonnegative;
- row count и set equality с `core_matches`;
- notebook исполняется сверху вниз в чистом процессе.

## 8. Воспроизводимость

Фиксируются seed, versions, cutoff, feature schema, model parameters, runtime и experiment ID. Если модель детерминирована не полностью, выполняются повторные seeds на development folds; в финальном notebook seed фиксируется.
