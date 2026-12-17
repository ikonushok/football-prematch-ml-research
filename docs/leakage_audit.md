# Leakage audit

## 1. Неподвижный инвариант

Для матча с kickoff `t` каждая входная величина должна быть функцией только данных с availability time `< t`. Наличие строки в файле не означает, что значение было доступно до матча.

## 2. Реестр рисков

| ID | Риск | Типичный антипример | Обязательная защита | Проверка |
|---|---|---|---|---|
| L01 | target leakage | голы/угловые текущего core match в features | явный target denylist | assert columns + mutation test |
| L02 | current-row rolling leakage | rolling без `shift(1)` | online state или shift внутри team chronology | synthetic two-match test |
| L03 | future rows in aggregates | group mean по полной таблице | fit/aggregate на `availability_time < t` | compare offline vs online calculation |
| L04 | simultaneous-match leakage | update после первого матча одинакового kickoff | predict whole timestamp batch first | equal-time fixture test |
| L05 | train/test overlap | test rows попадают в `Take`/concat train | match_id set disjointness | set intersection assert |
| L06 | core/open duplication | одна игра дважды через `core_matches` и `open_matches` | canonical deduplication по `match_id` | uniqueness and source-priority test |
| L07 | future H2H | фильтр только по season, не по kickoff | strict `availability_time < kickoff` | handcrafted future-removal test |
| L08 | global preprocessing | median/IQR/scaler по всему dataset | estimator fitted per training fold | inspect fitted sample IDs |
| L09 | future standings | final season table как pre-match feature | reconstruct standings online | compare round-1 standings with priors |
| L10 | future rating | ranking snapshot после kickoff | backward as-of join | assert source timestamp |
| L11 | forbidden odds / external timing | любые bookmaker odds; lineup после prediction mode | denylist odds + source availability contract | source audit + maximum joined timestamp check |
| L12 | event leakage | events текущего матча используются для него же | aggregate only completed prior matches | remove current match and compare |
| L13 | event vocabulary leakage | rare-code selection/mapping по validation labels | fit vocabulary/mapping on train only | unseen-code fixture |
| L14 | imputation leakage | medians до internal validation split | pipeline fit only on train | expected median unit test |
| L15 | label-dependent filtering | удалить outliers по будущему target | thresholds from train or no target filtering | fold-local threshold audit |
| L16 | hyperparameter leakage | repeated tuning on December holdout | locked holdout and experiment registry | change log review |
| L17 | forbidden spring refit | `.fit` during evaluation loop | separate frozen estimator/state APIs | monkeypatch fit to raise |
| L18 | post-match availability ambiguity | result/event state updated до завершения матча | explicit completion/availability time | delayed-match fixture |

## 3. Особые риски файлов задания

`core_matches` является частью `open_matches`. Поэтому нельзя считать присутствие core row дополнительным независимым наблюдением. Каноническая таблица должна:

1. дедуплицировать по `match_id`;
2. использовать `core_matches` только для membership/evaluation contract;
3. не переносить target columns core rows в prematch features;
4. при предсказании последовательно фильтровать `open_matches` по времени, даже если файл уже содержит будущие результаты.

## 4. Event feeds

- Mapping codes строится без весенних labels.
- Сходство с Wyscout не считается доказательством семантики.
- Counts текущего матча недоступны до kickoff и не используются.
- Feed coverage само по себе может кодировать сезон/league/vendor; missingness допускается как признак только после проверки стабильности.
- Если feeds содержат исправления или ingestion timestamps, используется реальное время доступности, а не только event minute.

## 5. Model freeze audit

Evaluation pipeline должен разделять:

```text
FrozenModel.predict(features)
FeatureState.snapshot(kickoff)
FeatureState.update(completed_match)
```

В evaluation loop запрещены `fit`, `partial_fit`, подбор параметров, пересчёт imputer/scaler/category vocabulary и изменение ensemble weights. Разрешены только deterministic state updates по завершённым матчам.

## 6. Минимальные leakage tests до сдачи

1. Добавление искусственного будущего матча не меняет прошлые features/predictions.
2. Изменение target текущего матча не меняет его prediction.
3. Изменение результата прошлого матча меняет только более поздние predictions.
4. Перестановка строк при сохранении timestamps не меняет результат.
5. Матчи одинакового kickoff не влияют друг на друга.
6. `train_ids ∩ validation_ids = ∅` для каждого fold.
7. Все as-of timestamps строго меньше kickoff.
8. Evaluation падает при попытке вызвать model fit.
9. Output IDs в точности совпадают с core IDs.

## 7. Фактические наблюдения EDA

- L05/L06: уникальность core/open, subset и непересечение диагностических fold IDs подтверждены статически; pipeline tests ещё не запускались.
- L04/L18: 84 совпадения kickoff одной команды, 275 соседних пар с интервалом <=2 ч, 455 <=3 ч и 1 697 <=24 ч. Оригинальный `shift(1)` недостаточен; строгое availability для истории и fit обязательно.
- L12/L13/L18: в development конечная метка event_time позже kickoff более чем на 24 ч у 0/41/1112 матчей feed1/2/3. event_time/clock_time не доказывают publication time; глобальные event duplicates не проверены.
- L01/L11: raw targets, stats/extra_time и все текущие события — denylist; odds запрещены.
- L16: декабрьские model metrics E000 сохраняются отдельно и не просматриваются до фиксации модели.

Вердикт temporal reviewer: HOLD (L18), остальные L01–L17 не закрыты на уровне реализации; диагностические результаты не равны PASS тестам. Лаги 3/24 ч — sensitivity scenarios, не доказанная гарантия. Условия закрытия: availability ledger с подтверждённым временем или явно обоснованным консервативным допущением/оговоркой и delayed-match fixtures; строгие as-of, equal-time, mutation, future invariance, frozen-fit и output tests. Если доступность не установлена, не включать соответствующий источник в строгий pipeline.

## 8. E011: проверка реализации и доступности

Вердикт **HOLD** для строгого использования данных с неподтверждённым временем публикации. Результаты сценария +3 ч остаются исследовательскими. Доказательства находятся в [E011](../experiments/results/E011/summary.json), [coverage](../experiments/results/E011/coverage.json) и [проверках контрактов](../experiments/results/E011/contracts.json).

| Риск | Статус E011 | Основание |
|---|---|---|
| L01–L03 | Проверено для используемого state при заданной availability | current-target mutation, прошлые результаты и хронологическая обработка в test_feature_state |
| L04 | Проверено для синтетических случаев | equal-kickoff и row-order tests |
| L05–L06 | Проверено для development | непересечение fold IDs, canonical tests, совпадение hashes масок |
| L07 | Не применимо к отдельному H2H | отдельный H2H признак отсутствует |
| L08, L14 | Проверено статически | imputer/scaler обучаются внутри fold; отдельного аудита fit IDs всех исторических запусков нет |
| L09–L10 | Не применимо | standings и внешние рейтинги не используются |
| L11 | Проверено для текущего набора признаков | явные списки колонок не содержат odds; внешние источники заблокированы |
| L12–L13 | Сценарий | тест прошлых событий и train-only vocabulary; публикация feed не подтверждена |
| L15 | Проверено для метрик | маски определяются валидностью labels, одинаковы для всех кандидатов |
| L16 | Ограничение | F1–F3 использовались для выбора; декабрь уже оценивался; H2 не доказан как независимый |
| L17 | Проверено для E011 replay | fit до predict, frozen state и sequential state разделены; отдельный финальный spring run не выполнен |
| L18 | HOLD | время окончания и публикации отсутствует, +3/+24 ч не являются гарантией |

### Реестр источников E011

| Источник | Смысл и область | Доступность и ключ | Пропуски и статус |
|---|---|---|---|
| *_90 open | Итоги основного времени, четыре targets | match_id, kickoff +3 ч в сценарии, строго раньше прогноза | Независимые counts по target; публикация HOLD |
| xg_*, shots_* и прочие *_h/a | Статистика завершённого матча, точный смысл сокращений и границы ET частично неизвестны | match_id, source timestamp отсутствует | В E011 только train coverage, не используются как признаки |
| feed1/2/3 event, event_time | Коды provider-specific, семантика не установлена | match_id, event_time не подтверждает публикацию; сценарий +3 ч | Отсутствие наблюдений не приравнивать к нулю; E006 использует только feed1, HOLD |
| league/team IDs | Структурные идентификаторы матча | match_id, предполагается известность до kickoff | Проверить контракт идентификаторов перед сдачей |


## 9. E012

EWMA использует только appearances с availability_time строго раньше kickoff. Веса зависят от прошедших дней с kickoff; пропуски не увеличивают знаменатель. Priors берутся из point-in-time state. Тесты проверяют строгую границу, перестановку строк и прямой расчёт. Модели и imputer обучены до каждого окна, выбор half-life выполнен на внутренних окнах. L18 остаётся HOLD, поскольку оба лага синтетические. L01–L06 и L08/L14 проверены в пределах сценария тестами и кодом; L07/L09–L13 не добавлялись как новые источники. L15–L17 сохраняют ограничения E011. Весна и декабрь не оценивались.


## 10. E013

Elo хранит ожидаемый результат на kickoff и обновляет рейтинг только после availability. Матчи с одинаковым kickoff используют одинаковое предшествующее состояние. Тесты проверяют строгую границу, порядок строк и пропуски голов. Параметры Elo фиксированы. L18 остаётся HOLD из-за синтетического времени публикации. L05/L06/L08/L14 проверены в пределах development pipeline; внешние источники и финальный spring run не проверялись.


## E015R1

Инновация использует сохранённое на kickoff ожидание. Обновление выполняется только при availability строго раньше очередного kickoff. Тесты проверяют границу, влияние прошлого результата и инвариантность к будущим целям. L18 остаётся HOLD из-за синтетической доступности. Параметры фиксированы, refit в evaluation отсутствует.


## E016R1

Истории статистики и priors используют только строки с availability строго раньше kickoff. Пропуски не заменяются нулями, покрытие учитывается отдельно. Препроцессинг обучается внутри фолда. Тесты проверяют строгую границу и инвариантность к изменению текущего результата. L18 остаётся HOLD: время публикации статистики не подтверждено, +3 ч — сценарий.


## E017

Календарь, сезонные показатели и личные встречи используют только матчи с известными голами и availability строго раньше kickoff. Дни отдыха рассчитаны от последнего доступного kickoff. Расписание будущих матчей не используется. Тесты проверяют строгую границу, ориентацию команд и инвариантность к изменению будущих результатов. L18 остаётся HOLD из-за синтетической доступности.


## E017B

Ранг строится по результатам с availability строго раньше kickoff. Сила соперника использует его сезонный показатель на момент предыдущего kickoff. Номер тура проверен только как сценарий, время публикации не подтверждено. L18 остаётся HOLD.


## E018

Выборка, веса и число наблюдений для смешивания определяются на train до cutoff. Core membership не входит в признаки модели. Для обеих историй действует строгое availability < kickoff. L18 остаётся HOLD из-за синтетического времени доступности.


## E019

Кеш содержит только development ID и события до синтетической availability. Истории используют availability строго раньше kickoff. Словари и MI обучаются внутри train, MI использует раннюю часть train. Event timestamp совпадает с clock_time и не подтверждает время публикации. L18 остаётся HOLD.


## E020

Истории временных и зональных признаков используют только availability строго раньше kickoff. Равные timestamps не задают порядок переходов. L18 остаётся HOLD.


## E021

Последовательности строятся только для доступных прошлых матчей. При отсутствии надёжного seq временные ties исключаются. Словарь и SVD обучаются внутри train. L18 остаётся HOLD.

## E022

Доступность провайдера определяется по ранее доступным матчам. Словари обучены внутри фолдов, сравнения используют одинаковые core-маски. L18 остаётся HOLD из-за синтетического времени доступности.

## E023

Ожидания угловых для исторических остатков рассчитаны из предматчевых EWMA90 и доступных на тот момент приоров. Остатки входят в историю только при availability < kickoff. Проверка границы и изменения текущей цели выполнена в тесте. L18 остаётся HOLD из-за синтетического времени доступности.

## E024

Использованы предматчевые признаки E013. Импутация, масштабирование, интенсивность и модель доли обучены на полных парах до cutoff. Нулевые суммы участвуют только в модели интенсивности. L18 остаётся HOLD.

## E025

Масштабирование, коэффициенты и параметры распределений оценены на доступных до cutoff матчах. Прогнозы E013 и временные маски сохранены. Совместные likelihood рассчитаны на полных парах. L18 остаётся HOLD.

## E026 и E026B

Признаки E013 и E023 построены по доступной истории. Импутация, масштабирование и узлы GAM обучены внутри train. Модели заморожены на каждом фолде. Для общей модели сторон зеркальные признаки сопоставлены с исходными по match_id. Категориальные целевые кодировки не использованы. L18 остаётся HOLD.

## E027

Каждое внутреннее окно использует только доступные до его начала результаты. Импутация обучается на соответствующем train. Параметры выбираются по внутренним месяцам, внешние метрики в выборе не участвуют. Ранней остановки по внешним данным нет. L18 остаётся HOLD.

## E028

Компоненты для обучения весов и поправки построены на последовательных внутренних окнах с обучением до начала каждого окна. Внешние метки не участвуют в подборе весов. E009 использован только как историческая контрольная точка. L18 остаётся HOLD.
