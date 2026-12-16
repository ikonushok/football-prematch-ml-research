# Протокол временной валидации

## 1. Назначение

Протокол эмулирует проверку работодателя: модель обучена до начала evaluation interval, во время интервала её параметры не меняются, но состояния признаков обновляются результатами уже сыгранных матчей.

## 2. Временные области

После получения данных формируются три непересекающиеся области:

1. **Development history** — ранняя история для обучения и выбора ограниченного набора гиперпараметров.
2. **Rolling-origin validation folds** — не менее трёх последовательных окон, каждое длиной около трёх месяцев; каждое окно начинается после собственного cutoff.
3. **Locked December 2025 holdout** — пример проверки из notebook работодателя; после первого просмотра target metrics он не используется для tuning.

Весна 2026 (01.03–31.05) полностью исключена из разработки и является неизвестным employer test.

Конкретные границы development folds определяются только после schema audit: нельзя придумывать даты вне фактического покрытия. Предпочтение отдаётся одинаковому сезонному положению, чтобы снизить calendar-season shift.

## 3. Fit/update protocol для одного fold

Для cutoff `T0`:

1. оставить для fit только матчи с `kickoff < T0`;
2. построить vocabularies, imputers, scalers и clipping thresholds только на этой части;
3. обучить модель ровно один раз;
4. заморозить estimator и preprocessing;
5. инициализировать feature state историей до `T0`;
6. пройти validation matches по kickoff;
7. для группы одинакового kickoff сначала получить все прогнозы;
8. после завершения группы обновить state фактическими результатами и lagged event aggregates;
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

При `y=0` член `y*log(y/mu)` считается равным нулю. `mu` должен быть конечным и положительным; для вычисления используется `max(mu, 1e-9)`, но факт клиппирования отдельно логируется.

Метрики сумм:

```text
MAE_total_goals   = MAE(y_home_goals + y_away_goals,
                        mu_home_goals + mu_away_goals)
MAE_total_corners = MAE(y_home_corners + y_away_corners,
                        mu_home_corners + mu_away_corners)
```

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

Гиперпараметры выбираются по заранее зафиксированной агрегированной функции, например среднему normalized rank официальных метрик across development folds. Нельзя после просмотра результатов менять primary metric под выигравшую модель.

Кандидат допускается на locked holdout, если:

- проходит leakage audit;
- predictions конечны и неотрицательны;
- показал improvement в большинстве folds;
- не имеет одной доминирующей деградации;
- estimated full-run runtime имеет минимум двукратный запас к 6 часам.

После locked holdout допускается только исправление доказанной ошибки реализации. Любое изменение модели требует нового experiment ID и делает прежний holdout development data; тогда нужен новый закрытый holdout.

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
