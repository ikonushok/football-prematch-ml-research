# Сводка метрик экспериментов

Последнее обновление: 17 декабря 2026 года. Таблица предназначена для
обзорного сравнения. Единственные источники точных результатов —
[`experiment_log.csv`](experiment_log.csv) и JSON-артефакты в
[`results/`](results/). Метрики development — средние по F1–F3 с одинаковым весом folds. Прочерк означает отсутствие измерения.

<!-- experiments-table-start -->
| Эксперимент | Статус | Набор признаков / параметры | MAE: голы хозяев | MAE: голы гостей | MAE: угловые хозяев | MAE: угловые гостей | Девианс: голы хозяев | Девианс: голы гостей | Девианс: угловые хозяев | Девианс: угловые гостей | MAE: всего голов | MAE: всего угловых | Время, с | Артефакт |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| E000 | завершён | employer_notebook_baseline | — | — | — | — | — | — | — | — | — | — | 2.506 | [результат](results/E000/run_status.json) |
| E001 | завершён | league_priors; none | 1.0297 | 0.9000 | 2.2564 | 2.0684 | 1.2589 | 1.2563 | 1.6751 | 1.6415 | 1.3433 | 2.6926 | 159.279 | [результат](results/E001/metrics.json) |
| E002 | завершён | team_for_against_expanding; selected shrinkage=10.0; grid=[1.0, 3.0, 5.0, 10.0, 20.0] | 0.9904 | 0.9208 | 2.1790 | 2.0617 | 1.2160 | 1.2178 | 1.5862 | 1.5879 | 1.3377 | 2.6652 | 165.798 | [результат](results/E002/metrics.json) |
| E002S24 | завершён | team_for_against_expanding; registered k=10; availability lag=24h | 0.9904 | 0.9208 | 2.1789 | 2.0616 | 1.2161 | 1.2178 | 1.5861 | 1.5879 | 1.3377 | 2.6654 | 165.844 | [результат](results/E002S24/metrics.json) |
| E003 | завершён | point_in_time_team_league_rates; selected alpha=0.1; grid=[0.01, 0.1, 1.0] | 0.9851 | 0.8717 | 2.1704 | 1.9968 | 1.1892 | 1.1895 | 1.5410 | 1.5451 | 1.3441 | 2.6746 | 195.338 | [результат](results/E003/metrics.json) |
| E004 | завершён | team_league_venue_rates; alpha=0.1; variant=venue_decay_90 | 0.9847 | 0.8697 | 2.1657 | 1.9933 | 1.1827 | 1.1839 | 1.5337 | 1.5397 | 1.3391 | 2.6673 | 253.805 | [результат](results/E004/metrics.json) |
| E005 | завершён | compact_point_in_time_tabular; {"l2_regularization": 1.0, "learning_rate": 0.08, "max_iter": 120, "max_leaf_nodes": 15, "min_samples_leaf": 100} | 0.9815 | 0.8715 | 2.1669 | 1.9903 | 1.1769 | 1.1753 | 1.5306 | 1.5387 | 1.3325 | 2.6676 | 241.39 | [результат](results/E005/metrics.json) |
| E006 | завершён | base_plus_lagged_event_profiles; E005 shallow_15; feed1 top-20 neutral codes; min_train_matches=500 | 0.9799 | 0.8708 | 2.1653 | 1.9908 | 1.1753 | 1.1758 | 1.5294 | 1.5385 | 1.3309 | 2.6649 | 396.885 | [результат](results/E006/metrics.json) |
| E007 | отклонён | corner_base_features; NB2 corners; alpha=0.1; l2=1.0; max_iter=100 | 0.9815 | 0.8715 | 2.1731 | 1.9979 | 1.1769 | 1.1753 | 1.5413 | 1.5467 | 1.3325 | 2.6765 | 264.977 | [результат](results/E007/metrics.json) |
| E008 | отклонён | compact_point_in_time_tabular; Poisson GBDT shallow_15; sequential versus cutoff-frozen state | 0.9815 | 0.8715 | 2.1669 | 1.9903 | 1.1769 | 1.1753 | 1.5306 | 1.5387 | 1.3325 | 2.6676 | 231.039 | [результат](results/E008/metrics.json) |
| E009 | завершён | best_validated_components; E005/E006 blend; selected weight_e006=0.75; grid=[0.0,0.25,0.5,0.75,1.0] | 0.9804 | 0.8706 | 2.1652 | 1.9903 | 1.1753 | 1.1747 | 1.5290 | 1.5380 | 1.3311 | 2.6649 | 421.855 | [результат](results/E009/metrics.json) |
| E010 | источник заблокирован | base_plus_external_snapshot; requires source timestamp downloader and fallback | — | — | — | — | — | — | — | — | — | — | — | — |
| E011 | завершён | historical replay; historical selected; paired seed=42 | — | — | — | — | — | — | — | — | — | — | 498.851 | [результат](results/E011/summary.json) |
| E012 | завершён | E005 plus selected shrunk team EWMA; half-lives 30/90/365; k=10; selected 90/90/30 days; random_state=42 | 0.9744 | 0.8689 | 2.1517 | 1.9781 | 1.1664 | 1.1680 | 1.5138 | 1.5201 | 1.3305 | 2.6652 | 538.327 | [результат](results/E012/run_status.json) |
| E012S24 | завершён | E005 plus selected shrunk team EWMA; half-lives 30/90/365; k=10; selected 90/90/30 days; random_state=42 | 0.9743 | 0.8674 | 2.1488 | 1.9772 | 1.1666 | 1.1678 | 1.5135 | 1.5198 | 1.3295 | 2.6630 | 544.503 | [результат](results/E012S24/run_status.json) |
| E012A | завершён | E005 plus 8 expanding-shrunk team rates; k=10; random_state=42; E005 shallow_15 | 0.9809 | 0.8715 | 2.1655 | 1.9897 | 1.1767 | 1.1752 | 1.5306 | 1.5382 | 1.3321 | 2.6669 | 186.988 | [результат](results/E012A/run_status.json) |
| E013 | завершён | E005 + EWMA90 + margin Elo; E005 shallow_15; Elo K20 home60 scale400 cap2; seed42 | 0.9690 | 0.8683 | 2.1471 | 1.9734 | 1.1571 | 1.1636 | 1.5075 | 1.5145 | 1.3292 | 2.6627 | 282.218 | [результат](results/E013/summary.json) |
| E014 | ошибка | joint attack/defence; ridge=20; max_iter=400 | — | — | — | — | — | — | — | — | — | — | — | [результат](results/E014/run_status.json) |
| E014R1 | отклонён | joint team attack/defence; league and season; ridge=20; variant=decay_365 | 0.9843 | 0.8818 | 2.1860 | 2.0097 | 1.1919 | 1.1955 | 1.5637 | 1.5632 | 1.3387 | 2.7077 | 32.358 | [результат](results/E014R1/run_status.json) |
| E015 | ошибка | score-driven states | — | — | — | — | — | — | — | — | — | — | — | [результат](results/E015/run_status.json) |
| E015R1 | отклонён | E013 + score-driven attack/defence; best=step08_half180; fixed steps; seed=42 | 0.9679 | 0.8662 | 2.1414 | 1.9697 | 1.1545 | 1.1617 | 1.4999 | 1.5080 | 1.3294 | 2.6604 | 283.067 | [результат](results/E015R1/run_status.json) |
| E016R1 | отклонён | E013 + statistic histories; best=all; EWMA90; shrinkage 10/50; delay=3h; seed=42 | 0.9647 | 0.8645 | 2.1426 | 1.9714 | 1.1502 | 1.1581 | 1.5007 | 1.5062 | 1.3264 | 2.6634 | 437.898 | [результат](results/E016R1/run_status.json) |
| E017 | отклонён | E013 + match context; best=season; EWMA90; season/h2h shrinkage 5; delay=3h; seed=42 | 0.9664 | 0.8652 | 2.1449 | 1.9703 | 1.1528 | 1.1619 | 1.5051 | 1.5103 | 1.3288 | 2.6629 | 396.692 | [результат](results/E017/run_status.json) |
| E017B | отклонён | E013 + season + context strength; best=strength; EWMA90; season shrinkage 5; opposition 90d; delay=3h; seed=42 | 0.9665 | 0.8648 | 2.1426 | 1.9710 | 1.1527 | 1.1609 | 1.5018 | 1.5095 | 1.3285 | 2.6611 | 407.153 | [результат](results/E017B/run_status.json) |
| E018 | отклонён | E013; population adaptation; best=pooled; EWMA90; weight shrinkage 50; pooling 500; delay=3h; seed=42 | 0.9681 | 0.8674 | 2.1475 | 1.9754 | 1.1552 | 1.1626 | 1.5068 | 1.5129 | 1.3293 | 2.6637 | 430.522 | [результат](results/E018/run_status.json) |
| E019 | отклонён | E013 + neutral event profiles; best=feed1_support500; top20/50, support500, MI20, side20; delay=3h; seed=42 | 0.9667 | 0.8661 | 2.1452 | 1.9708 | 1.1531 | 1.1613 | 1.5036 | 1.5098 | 1.3283 | 2.6616 | 1597.0 | [результат](results/E019/run_status.json) |
| E020 | отклонён | E013 + frequency + temporal/spatial; best=feed1_time; top20 frequency; 15-minute bins; top5 interaction codes; delay=3h; seed=42 | 0.9678 | 0.8672 | 2.1475 | 1.9715 | 1.1564 | 1.1630 | 1.5077 | 1.5127 | 1.3288 | 2.6618 | 519.052 | [результат](results/E020/run_status.json) |
| E021 | отклонён | E013 + frequency/time + sequences; best=feed1_bigrams; support=100; top30; SVD8; seed=42; delay=3h | 0.9670 | 0.8665 | 2.1470 | 1.9714 | 1.1555 | 1.1623 | 1.5069 | 1.5126 | 1.3291 | 2.6630 | 850.857 | [результат](results/E021/run_status.json) |
| E022 | отклонён | Provider fusion; best=late; top20 per feed; equal late fusion; delay=3h; seed=42 | 0.9681 | 0.8675 | 2.1469 | 1.9721 | 1.1559 | 1.1629 | 1.5070 | 1.5131 | 1.3285 | 2.6613 | 401.621 | [результат](results/E022/run_status.json) |
| E023 | отклонён | Corner features; best=adjusted; half-lives 30/90/365; shrinkage=10; delay=3h; seed=42 | 0.9689 | 0.8666 | 2.1460 | 1.9718 | 1.1559 | 1.1619 | 1.5059 | 1.5114 | 1.3296 | 2.6637 | 127.419 | [результат](results/E023/run_status.json) |
| E024 | отклонён | Corner total/share; best=independent_pairs; Poisson total; weighted binomial share; C=0.1; delay=3h; seed=42 | 0.9690 | 0.8683 | 2.1471 | 1.9734 | 1.1571 | 1.1636 | 1.5075 | 1.5145 | 1.3292 | 2.6627 | 49.02 | [результат](results/E024/run_status.json) |
| E025 | отклонён | Count distributions; best=glm_nb; matched Poisson/NB2; ridge=0.01/20; delay=3h; seed=42 | 0.9690 | 0.8683 | 2.1501 | 1.9732 | 1.1571 | 1.1636 | 1.5134 | 1.5159 | 1.3292 | 2.6615 | 45.378 | [результат](results/E025/run_status.json) |
| E026 | отклонён | Learner families; best=rich_hist; fixed 120 rounds; seed=42; delay=3h | 0.9690 | 0.8683 | 2.1481 | 1.9723 | 1.1571 | 1.1636 | 1.5084 | 1.5136 | 1.3292 | 2.6616 | 155.016 | [результат](results/E026/run_status.json) |
| E026B | отклонён | Family extensions; best=gam; GAM hinges; Tweedie 1.5; shared Hist; corner CatBoost; seed=42; delay=3h | 0.9637 | 0.8653 | 2.1476 | 1.9708 | 1.1604 | 1.1689 | 1.5116 | 1.5142 | 1.3270 | 2.6600 | 93.358 | [результат](results/E026B/run_status.json) |
| E027 | отклонён | Temporal HPO; best=selected; 8 configs/family; 3 inner months; seed=42; delay=3h | 0.9684 | 0.8660 | 2.1499 | 1.9749 | 1.1571 | 1.1634 | 1.5076 | 1.5152 | 1.3295 | 2.6645 | 1189.626 | [результат](results/E027/run_status.json) |
| E028 | отклонён | Residual and ensemble; best=weighted; 3 OOF months; simplex weights; seed=42; delay=3h | 0.9684 | 0.8665 | 2.1439 | 1.9707 | 1.1557 | 1.1625 | 1.5026 | 1.5095 | 1.3287 | 2.6592 | 259.892 | [результат](results/E028/run_status.json) |
<!-- experiments-table-end -->

## Ограничения интерпретации

- E002 прошёл заранее зарегистрированное сравнение с E001: общий score 0.9783,
  улучшение во всех трёх folds и отсутствие ухудшения любой метрики более чем на 5%.
- Доступность результатов через `+3 ч` — рабочий сценарий, а не подтверждённое
  источником время публикации. E002S24 (`+24 ч`) изменил ни одну macro-метрику
  не более чем на 0.012% относительно E002. Это не доказывает фактическое время
  доступности источника.
- E003 прошёл сравнение с E002: общий score 0.9814, улучшение во всех трёх folds
  и отсутствие деградации более 5%.
- E004 выбрал вариант `venue_decay_90` относительно E003: общий score 0.9968,
  улучшение во всех трёх folds и отсутствие деградации более 5%.
- E005 выбрал Poisson GBDT `shallow_15` относительно E004: общий score 0.9978,
  улучшение во всех трёх folds и отсутствие деградации более 5%.
- E006 принят относительно E005: общий score 0.9993, улучшение в F1 и F3,
  небольшое ухудшение в F2 (`+0.028%`) и отсутствие деградации более 5%.
  Временная доступность событий не подтверждена источником: используется
  сценарное ограничение `event_time < kickoff + 3 ч`.
- E007 отклонён относительно E005: общий score 1.0022, ни одного улучшившегося
  fold и ухудшение всех основных метрик угловых. Оценённая сверхдисперсия
  угловых была положительной, но NB2 не дала выигрыша вне выборки.
- E008 отклонён: sequential state полностью воспроизвёл E005 (score 1.0000),
  а frozen cutoff state ухудшил результат во всех трёх folds (общий score
  1.0047). Это подтверждает практическую ценность последовательного обновления
  point-in-time состояния, но не создаёт нового кандидата для финальной модели.
- E009 принял ансамбль с весом E006 `0.75`: общий score 0.9992 относительно
  E005, улучшение во всех трёх folds и отсутствие деградации более 5%.
  Ансамбль дал небольшой прирост относительно E006 по суммарным голам и
  большинству основных метрик.
- Декабрь 2025 — закрытый holdout; метрики E000 не использовались для выбора модели.
- Весна 2026 не читалась и остаётся employer evaluation data.

## Locked December holdout E009

После фиксации модели E009 выполнена однократная проверка на December 2025.
Метрики не использовались для изменения модели или весов.

| Метрика | Значение | Наблюдений |
|---|---:|---:|
| MAE: голы хозяев | 0.9637 | 2211 |
| MAE: голы гостей | 0.8806 | 2211 |
| MAE: угловые хозяев | 2.1298 | 2171 |
| MAE: угловые гостей | 1.9730 | 2171 |
| MAE: всего голов | 1.3057 | 2211 |
| MAE: всего угловых | 2.6288 | 2171 |
| Девианс: голы хозяев | 1.1684 | 2211 |
| Девианс: голы гостей | 1.1663 | 2211 |
| Девианс: угловые хозяев | 1.5090 | 2171 |
| Девианс: угловые гостей | 1.5219 | 2171 |

Runtime holdout: `289.562 с`. Полный артефакт находится в приватном каталоге
[`E009/holdout_private`](results/E009/holdout_private/); вес E006 зафиксирован
на `0.75`, spring не читался.


## Диагностика E011

Исторические значения выше сохранены. Повторный replay и парные интервалы находятся в [summary.json](results/E011/summary.json) и [paired_macro.json](results/E011/paired_macro.json). Для E009/E006 интервал включает 1.
