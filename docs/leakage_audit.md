# Leakage audit

## 1. Неподвижный инвариант

Для матча с kickoff `t` каждая входная величина должна быть функцией только данных с availability time `< t`. Наличие строки в файле не означает, что значение было доступно до матча.

## 2. Реестр рисков

| ID | Риск | Типичный антипример | Обязательная защита | Проверка |
|---|---|---|---|---|
| L01 | target leakage | голы/угловые текущего core match в features | явный target denylist | assert columns + mutation test |
| L02 | current-row rolling leakage | rolling без `shift(1)` | online state или shift внутри team chronology | synthetic two-match test |
| L03 | future rows in aggregates | group mean по полной таблице | fit/aggregate на `kickoff < t` | compare offline vs online calculation |
| L04 | simultaneous-match leakage | update после первого матча одинакового kickoff | predict whole timestamp batch first | equal-time fixture test |
| L05 | train/test overlap | test rows попадают в `Take`/concat train | match_id set disjointness | set intersection assert |
| L06 | core/open duplication | одна игра дважды через `core_matches` и `open_matches` | canonical deduplication по `match_id` | uniqueness and source-priority test |
| L07 | future H2H | фильтр только по season, не по kickoff | strict `past_time < current_time` | handcrafted future-removal test |
| L08 | global preprocessing | median/IQR/scaler по всему dataset | estimator fitted per training fold | inspect fitted sample IDs |
| L09 | future standings | final season table как pre-match feature | reconstruct standings online | compare round-1 standings with priors |
| L10 | future rating | ranking snapshot после kickoff | backward as-of join | assert source timestamp |
| L11 | odds/lineup timing | closing odds или confirmed lineup после prediction mode | source timestamp + mode contract | maximum joined timestamp check |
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

## 7. Статус

Методологический аудит сформирован. Фактический field-level audit заблокирован до появления оригинальных Parquet и notebook. Ни один риск нельзя считать закрытым только на основании документа — для закрытия требуется соответствующий тест на реальной схеме.
