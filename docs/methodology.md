# Методология прематч-прогноза четырёх счётчиков

## 1. Цель и контракт прогноза

Для каждого матча с временем начала `t` нужно получить четыре неотрицательных конечных ожидания:

```text
home_goals, away_goals, home_corners, away_corners
```

Прогноз использует только информацию, существовавшую строго раньше `t`. Параметры моделей на весеннем периоде фиксированы. После завершения очередного матча разрешено обновлять только состояния признаков: историю команд, рейтинги, rolling/EWMA-агрегаты и league priors.

Эта разница принципиальна:

- **model fit** оценивает коэффициенты/структуру и во время evaluation запрещён;
- **state update** детерминированно добавляет результат уже сыгранного матча в историю и разрешён условиями задания.

## 2. Единица наблюдения и временная семантика

Каноническая таблица матчей должна содержать один `match_id`, один kickoff timestamp, league/season/round, home/away team IDs и четыре targets. До feature engineering данные сортируются по `(kickoff_time, match_id)`.

Для матчей с одинаковым kickoff действует batch rule:

1. сформировать признаки и прогнозы для **всех** матчей группы;
2. только при наступлении подтверждённой доступности результатов обновить состояния; завершение kickoff-группы само по себе не даёт доступности.

Это исключает искусственный обмен информацией между одновременными матчами.

## 3. Point-in-time слой

Каждый признак регистрируется в availability ledger:

| Поле | Смысл |
|---|---|
| `feature_name` | стабильное имя |
| `source_table` | исходная таблица/внешний источник |
| `observed_at` | когда факт реально стал известен |
| `effective_cutoff` | максимальное допустимое время события |
| `aggregation_window` | окно или decay |
| `lag_rule` | обязательный лаг, `availability_time < kickoff`; kickoff сам по себе недостаточен |
| `missing_policy` | prior/imputation и момент его оценки |
| `owner_test` | тест, подтверждающий отсутствие будущих строк |

Все joins — либо по неизменяемому идентификатору, либо as-of с условием `source_time < kickoff`. Любая статистика preprocessing — median, category map, scaling, clipping threshold — оценивается только на training portion соответствующего fold.

## 4. Источники признаков

### 4.1. Безопасное ядро

- league/season/round и календарный контекст;
- home/away flags;
- число завершённых матчей команды;
- expanding и EWMA средние забитых/пропущенных голов;
- отдельные expanding/EWMA средние угловых for/against;
- home/away-specific состояния;
- league priors с shrinkage для редких и новых команд;
- дни отдыха, только из уже известных kickoff timestamps;
- rating differences, обновлённые после прошлых матчей.

Для каждой rolling-операции текущая строка исключается; строгий availability gate обязателен, `shift(1)` сам по себе недостаточен.

### 4.2. Событийные ленты

Неизвестные `event1`, `event2`, … нельзя переименовывать по аналогии с Wyscout. Декодирование выполняется только на исторической training части:

1. построить частоты по feed, команде, времени матча и относительной стороне;
2. исследовать совместную встречаемость, последовательности и позиции во времени;
3. сопоставить counts с известными итогами голов/угловых только на train;
4. проверить устойчивость mapping по сезонам и между тремя feeds;
5. присвоить нейтральные названия (`feed1_event17_count`), пока семантика не доказана;
6. агрегировать события матча только после его завершения и использовать их только при `availability_time < kickoff` следующего матча.

Основной безопасный вариант — не требовать точной семантики: использовать lagged team profiles по стабильным кодам, если они доступны до evaluation и дают повторяемый выигрыш. Event branch отключается, если mapping нестабилен или существенно увеличивает runtime.

### 4.3. Внешние данные

В основной pipeline внешние источники не включаются без трёх гарантий:
исторический timestamp, воспроизводимый downloader для будущих матчей и
graceful fallback. Букмекерские коэффициенты запрещены в любом виде.
Допустимые внешние данные (например, составы с доказанным временем публикации)
проверяются в обязательной исследовательской ветке E010 после locked holdout.
До подтверждения source contract E010 остаётся заблокированной, но не может
быть исключена из исследовательского плана.

## 5. Baseline ladder

Модели усложняются только после прохождения предыдущего уровня:

1. глобальное и league mean для каждого target;
2. shrunk rolling/EWMA team for/against rates;
3. attack/defence Poisson GLM с home advantage и league effects;
4. time-decayed Poisson;
5. CPU-friendly gradient boosting с Poisson objective;
6. event-derived lagged features;
7. negative binomial/overdispersion branch для corners;
8. ансамбль только при устойчивом paired gain на нескольких temporal folds.

Отдельные модели строятся как минимум для голов и угловых; practically допустимы четыре regressors либо по два home/away regressors на каждый тип счётчика. Предсказания клиппируются снизу малым `epsilon` только для расчёта deviance, а не для сокрытия невалидного output.

## 6. Рекомендуемая основная архитектура

### 6.1. Прозрачный baseline

Для target `y` команды строятся атакующее состояние `A_team` и защитное `D_team`, с shrinkage к league mean:

```text
A_team = (sum_for + k * league_mean) / (n_matches + k)
D_team = (sum_against + k * league_mean) / (n_matches + k)
lambda_home = league_home_mean * A_home * D_away
lambda_away = league_away_mean * A_away * D_home
```

Отдельные состояния нужны для голов и угловых. `k` выбирается только на training folds.

### 6.2. Основная ML-модель

Poisson boosting получает компактный набор point-in-time признаков: shrunk rates, EWMA, rating difference, sample sizes, venue splits, rest and league context. Это сочетает count-compatible loss и нелинейные взаимодействия без GPU.

### 6.3. Frozen spring simulation

На cutoff перед 01.03.2026 (календарная интерпретация оригинала, с отдельным availability gate):

1. fit feature preprocessors и model coefficients;
2. сохранить frozen bundle;
3. пройти матчи весны хронологически;
4. предсказывать batch одинаковых kickoff;
5. после доступности результата обновлять только feature state;
6. не вызывать `.fit`, hyperparameter search или early stopping.

## 7. Выбор модели

Primary decision metric должна соответствовать заданию, но одного среднего недостаточно. Кандидат принимается, если:

- не ухудшает критично ни один из четырёх targets;
- улучшение повторяется в большинстве temporal folds;
- paired differences против baseline не объясняются одним сезоном/лигой;
- runtime и память имеют безопасный запас относительно 6 часов/64 ГБ;
- notebook воспроизводится сверху вниз без ручных действий;
- leakage audit закрыт.

Сложность модели не является самостоятельным преимуществом. Результаты Yeung et al. и Hubáček et al. поддерживают приоритет сильных рейтингов/табличных признаков над deep architecture; corner work показывает необходимость сравнивать и стороны, и суммы.

## 8. Организация реализации

Разработка ведётся вне notebook:

- `src/` содержит загрузку, point-in-time features, состояния, модели, метрики, validation и output checks;
- `scripts/` содержит выполняемые experiment runners и импортирует компоненты из `src/`;
- `experiments/` хранит реестр и результаты;
- `notebooks/` содержит только baseline работодателя и финальное решение.

Каждый вариант сначала реализуется в `src/`, затем запускается через `scripts/` под отдельным experiment ID. Лучший подтверждённый вариант только в конце оформляется в `notebooks/final_solution_v2.ipynb`. Этот notebook остаётся коротким orchestration/reporting layer и не дублирует алгоритмы из `src/`.

Полный контракт каталогов находится в `docs/code_organization.md`.

## 9. Что не входит в текущий этап

До появления оригинальных данных не определяются фактические поля, горизонты и coverage feeds. Ни один результат модели в документации не заявлен как полученный в этом проекте. Реализация начнётся только после schema/notebook audit и регистрации эксперимента.

## Уточнения по EDA

См. [research_report.md](research_report.md): отдельные valid counts для голов/угловых, shrinkage и venue fallback, необязательные xG/удары, feed1 первым. Сверхдисперсия мотивирует NB, но не доказывает OOS gain.
