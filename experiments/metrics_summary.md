# Сводка метрик экспериментов

Последнее обновление: 18 декабря 2026 года. Таблица предназначена для
обзорного сравнения. Единственные источники точных результатов —
[`experiment_log.csv`](experiment_log.csv) и JSON-артефакты в
[`results/`](results/). Метрики development — средние по F1–F3 с одинаковым весом folds. Прочерк означает отсутствие измерения.

Сортировка по убыванию выигрыша к текущему лидеру, пропуски в конце. Для V3, V4, V5 и R11C при наличии сравнимых прогнозов используем 100 × (1 − среднее 30 отношений ошибок по фолдам и метрикам). Для более ранних строк используем десять отношений средних ошибок. Исторические версии и сценарии +24 ч приведены для справки. Время V3 для этапов на готовых прогнозах и признаках отражает только соответствующий расчёт. Полные автономные запуски приведены в V335.

Архивные строки с прежним фильтром времени Feed1 участвуют в общей сортировке, но помечены как архивные и не влияют на выбор текущего лидера. Исторические ошибки оставлены для аудита. Для пересчёта R11C контроль — R04 без спорного блока.

Парный выигрыш рассчитан по одинаковым матчам внутри каждого фолда относительно лидера до запуска. Он определяет смену лидера и сохраняется при обновлении рейтинга. Статусы R02 и R04 отражают прежний порог отбора.

<!-- experiments-table-start -->
**Лидер F1–F3 при +3 ч — V605 `fixed_blend`.**

Сравнение предиктивных метрик на фолдах F1–F3. Регистрации без метрик
(воспроизводимость, аудиты, протоколы, блокировки, решения) — во второй таблице ниже.

| Эксперимент | К лидеру V605, % | Парный выигрыш к лидеру на момент запуска | Статус при регистрации | Набор признаков / параметры | MAE: голы хозяев | MAE: голы гостей | MAE: угловые хозяев | MAE: угловые гостей | Девианс: голы хозяев | Девианс: голы гостей | Девианс: угловые хозяев | Девианс: угловые гостей | MAE: всего голов | MAE: всего угловых | Время, с | Артефакт |
|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| V605 | 0.000000 | +0.019631% к V517 | завершён | Return of V520 activity/opponent branch stacking under leader V517.blend10 | 0.9490 | 0.8528 | 2.1208 | 1.9541 | 1.1407 | 1.1545 | 1.4843 | 1.4907 | 1.3201 | 2.6511 | 1.324 | [результат](results/V605/run_status.json) |
| V415R1 | 0.011658 | +0.035317% к V417S1 | частично | V417S1 full pipeline rebuilt with 24h delay | 0.9461 | 0.8521 | 2.1202 | 1.9535 | 1.1423 | 1.1556 | 1.4846 | 1.4920 | 1.3192 | 2.6527 | 304.611 | [результат](results/V415R1/run_status.json) |
| V520 | -0.001965 | — | источник заблокирован | Integrate retrained activity and opponent branches with leader | 0.9470 | 0.8522 | 2.1204 | 1.9534 | 1.1422 | 1.1561 | 1.4844 | 1.4904 | 1.3205 | 2.6529 | 0.926 | [результат](results/V520/run_status.json) |
| V517 | -0.019675 | +0.000307% к V508W | завершён | Recurrent released match sequence vs no-history and reversed controls | 0.9490 | 0.8533 | 2.1213 | 1.9547 | 1.1412 | 1.1544 | 1.4847 | 1.4916 | 1.3199 | 2.6511 | 50.290 | [результат](results/V517/run_status.json) |
| V508W | -0.020021 | +0.000124% к V509 | завершён | Nested dynamic model integration with empirical Bayes leader | 0.9481 | 0.8532 | 2.1215 | 1.9546 | 1.1420 | 1.1553 | 1.4840 | 1.4914 | 1.3198 | 2.6513 | 30.735 | [результат](results/V508W/run_status.json) |
| V516M1 | -0.020071 | -0.000060% к V508W | завершён | Fixed additive Poisson mixtures with current leader | 0.9482 | 0.8533 | 2.1216 | 1.9546 | 1.1420 | 1.1552 | 1.4840 | 1.4914 | 1.3198 | 2.6512 | 0.037 | [результат](results/V516M1/run_status.json) |
| V509 | -0.020117 | +0.003286% к V417S1 | завершён | Empirical Bayes team, opponent, league and season shrinkage | 0.9480 | 0.8532 | 2.1214 | 1.9546 | 1.1421 | 1.1554 | 1.4840 | 1.4914 | 1.3198 | 2.6514 | 22.330 | [результат](results/V509/run_status.json) |
| V509W | -0.020880 | -0.000716% к V509 | завершён | Hierarchical contribution selected on nested chronological forecasts | 0.9477 | 0.8530 | 2.1212 | 1.9544 | 1.1420 | 1.1557 | 1.4843 | 1.4915 | 1.3200 | 2.6518 | 9.617 | [результат](results/V509W/run_status.json) |
| V417S1 | -0.023503 | +0.000001% к V407 | завершён | V407 stacking finite-difference step sensitivity | 0.9467 | 0.8526 | 2.1208 | 1.9539 | 1.1430 | 1.1561 | 1.4848 | 1.4917 | 1.3202 | 2.6529 | 0.243 | [результат](results/V417S1/run_status.json) |
| V407 | -0.023503 | +0.008371% к V405 | завершён | Four-leader stack and drop-one attribution | 0.9467 | 0.8526 | 2.1208 | 1.9539 | 1.1430 | 1.1561 | 1.4848 | 1.4917 | 1.3202 | 2.6529 | 0.901 | [результат](results/V407/run_status.json) |
| V417FIX | -0.023503 | -0.000001% к V417S1 | завершён | Analytic-gradient stack; independently rebuilt twice from raw development data | 0.9467 | 0.8526 | 2.1208 | 1.9539 | 1.1430 | 1.1561 | 1.4848 | 1.4917 | 1.3202 | 2.6529 | 634.642 | [результат](results/V417FIX/run_status.json) |
| V523 | -0.026271 | -0.006639% к V517 | частично | Leader robustness: availability shifts, block ablations, guards | 0.9497 | 0.8533 | 2.1219 | 1.9548 | 1.1410 | 1.1538 | 1.4847 | 1.4919 | 1.3199 | 2.6509 | 596.767 | [результат](results/V523/run_status.json) |
| V405 | -0.031852 | +0.002252% к V404 | завершён | Target and target-pair specialization | 0.9475 | 0.8525 | 2.1209 | 1.9539 | 1.1424 | 1.1565 | 1.4849 | 1.4917 | 1.3207 | 2.6529 | 0.246 | [результат](results/V405/run_status.json) |
| V406 | -0.031852 | +0.000000% к V405 | завершён | Total reconciliation with nested strength selection | 0.9475 | 0.8525 | 2.1209 | 1.9539 | 1.1424 | 1.1565 | 1.4849 | 1.4917 | 1.3207 | 2.6529 | 0.237 | [результат](results/V406/run_status.json) |
| V404 | -0.034004 | +0.032075% к V321 | завершён | Simple mixtures of four leaders | 0.9486 | 0.8524 | 2.1209 | 1.9539 | 1.1416 | 1.1561 | 1.4848 | 1.4917 | 1.3207 | 2.6531 | 0.052 | [результат](results/V404/run_status.json) |
| V521 | -0.038711 | -0.019205% к V517 | завершён | Final ensemble across close v5 leaders | 0.9498 | 0.8538 | 2.1218 | 1.9553 | 1.1415 | 1.1538 | 1.4846 | 1.4921 | 1.3198 | 2.6507 | 8.233 | [результат](results/V521/run_status.json) |
| V524 | -0.039809 | -0.020136% к V517 | частично | Two clean autonomous leader runs (reproducibility audit) | 0.9499 | 0.8534 | 2.1216 | 1.9552 | 1.1408 | 1.1538 | 1.4858 | 1.4921 | 1.3200 | 2.6512 | 152.702 | [результат](results/V524/run_status.json) |
| V511 | -0.045210 | -0.025225% к V508W | завершён | Compound Poisson geometric corner expectations vs matched Poisson | 0.9481 | 0.8532 | 2.1223 | 1.9566 | 1.1420 | 1.1553 | 1.4852 | 1.4921 | 1.3198 | 2.6509 | 15.391 | [результат](results/V511/run_status.json) |
| V508 | -0.046756 | -0.026351% к V509 | завершён | Score-driven attack/defence fitted on historical Poisson likelihood | 0.9495 | 0.8540 | 2.1228 | 1.9550 | 1.1421 | 1.1547 | 1.4841 | 1.4916 | 1.3199 | 2.6506 | 37.192 | [результат](results/V508/run_status.json) |
| V409R1 | -0.047567 | -0.024265% к V407 | частично | Feature retraining only: smoothed, opponent, without_league | 0.9498 | 0.8518 | 2.1209 | 1.9535 | 1.1404 | 1.1564 | 1.4863 | 1.4903 | 1.3224 | 2.6541 | 696.494 | [результат](results/V409R1/run_status.json) |
| V409 | -0.052026 | -0.028697% к V407 | частично | Full retraining: smoothed, opponent, league_activity | 0.9497 | 0.8519 | 2.1207 | 1.9537 | 1.1398 | 1.1569 | 1.4866 | 1.4907 | 1.3225 | 2.6541 | 965.046 | [результат](results/V409/run_status.json) |
| V411 | -0.052506 | -0.029259% к V407 | частично | Full retraining: aux0, aux005, aux015, shots_control | 0.9500 | 0.8522 | 2.1206 | 1.9543 | 1.1406 | 1.1564 | 1.4845 | 1.4915 | 1.3222 | 2.6541 | 268.337 | [результат](results/V411/run_status.json) |
| V411R1 | -0.052506 | -0.029259% к V407 | частично | Feature retraining only: aux0, aux005, aux015, shots_control | 0.9500 | 0.8522 | 2.1206 | 1.9543 | 1.1406 | 1.1564 | 1.4845 | 1.4915 | 1.3222 | 2.6541 | 844.709 | [результат](results/V411R1/run_status.json) |
| V506 | -0.057955 | -0.038361% к V517 | завершён | Joint corner-shot learning via shot-credit weights in shared corner states | 0.9500 | 0.8519 | 2.1203 | 1.9539 | 1.1411 | 1.1563 | 1.4863 | 1.4909 | 1.3219 | 2.6550 | 67.674 | [результат](results/V506/run_status.json) |
| V519 | -0.058134 | -0.034683% к V417S1 | завершён | Mean calibration and median removal, chronological inner split | 0.9514 | 0.8560 | 2.1239 | 1.9568 | 1.1392 | 1.1510 | 1.4837 | 1.4906 | 1.3210 | 2.6538 | 0.162 | [результат](results/V519/run_status.json) |
| V513 | -0.058327 | -0.038419% к V508W | завершён | Shared latent Poisson tempo for goals and corners vs separate totals | 0.9501 | 0.8543 | 2.1225 | 1.9551 | 1.1411 | 1.1542 | 1.4846 | 1.4919 | 1.3206 | 2.6515 | 64.108 | [результат](results/V513/run_status.json) |
| V408 | -0.059671 | -0.036342% к V407 | частично | Full retraining: activity | 0.9500 | 0.8520 | 2.1210 | 1.9532 | 1.1408 | 1.1574 | 1.4861 | 1.4899 | 1.3224 | 2.6544 | 278.738 | [результат](results/V408/run_status.json) |
| V408R1 | -0.059671 | -0.036342% к V407 | частично | Feature retraining only: activity | 0.9500 | 0.8520 | 2.1210 | 1.9532 | 1.1408 | 1.1574 | 1.4861 | 1.4899 | 1.3224 | 2.6544 | 209.189 | [результат](results/V408R1/run_status.json) |
| V408R2 | -0.059671 | -0.036342% к V407 | частично | Same ensemble activity component ablations | 0.9500 | 0.8520 | 2.1210 | 1.9532 | 1.1408 | 1.1574 | 1.4861 | 1.4899 | 1.3224 | 2.6544 | 0.699 | [результат](results/V408R2/run_status.json) |
| V317 | -0.066138 | +0.009036% к V309 | завершён | Иерархическое сглаживание между лигами | 0.9508 | 0.8531 | 2.1206 | 1.9537 | 1.1413 | 1.1563 | 1.4844 | 1.4922 | 1.3212 | 2.6532 | 0.257 | [результат](results/V317/run_status.json) |
| V321 | -0.066157 | +0.000017% к V317 | завершён | Скрытая оборонительная устойчивость | 0.9504 | 0.8527 | 2.1214 | 1.9540 | 1.1407 | 1.1561 | 1.4853 | 1.4915 | 1.3222 | 2.6538 | 0.202 | [результат](results/V321/run_status.json) |
| V322 | -0.068042 | -0.001887% к V321 | завершён | Специализированная модель темпа матча | 0.9507 | 0.8528 | 2.1210 | 1.9545 | 1.1413 | 1.1565 | 1.4853 | 1.4923 | 1.3204 | 2.6526 | 0.237 | [результат](results/V322/run_status.json) |
| V309 | -0.076416 | +0.018363% к V308 | завершён | Conditional mixture | 0.9434 | 0.8522 | 2.1220 | 1.9544 | 1.1478 | 1.1582 | 1.4862 | 1.4924 | 1.3208 | 2.6546 | 0.218 | [результат](results/V309/run_status.json) |
| V316 | -0.079626 | -0.004400% к V309 | завершён | Адаптивные score-driven состояния | 0.9507 | 0.8529 | 2.1212 | 1.9542 | 1.1415 | 1.1560 | 1.4851 | 1.4922 | 1.3219 | 2.6537 | 0.153 | [результат](results/V316/run_status.json) |
| V609 | -0.081587 | -0.081668% к V605 | завершён | Joint totals model on V608 pressure proxies split by leader shares | 0.9520 | 0.8550 | 2.1217 | 1.9546 | 1.1398 | 1.1540 | 1.4847 | 1.4907 | 1.3233 | 2.6523 | 1.388 | [результат](results/V609/run_status.json) |
| V412 | -0.081614 | -0.058185% к V407 | частично | Full retraining: goals, with_xg, with_xg_shots | 0.9504 | 0.8528 | 2.1207 | 1.9540 | 1.1410 | 1.1570 | 1.4862 | 1.4915 | 1.3221 | 2.6541 | 630.760 | [результат](results/V412/run_status.json) |
| V412R1 | -0.081614 | -0.058185% к V407 | частично | Feature retraining only: goals, with_xg, with_xg_shots | 0.9504 | 0.8528 | 2.1207 | 1.9540 | 1.1410 | 1.1570 | 1.4862 | 1.4915 | 1.3221 | 2.6541 | 625.397 | [результат](results/V412R1/run_status.json) |
| V323 | -0.084267 | -0.018256% к V321 | завершён | Взаимодействие игровых стилей | 0.9506 | 0.8530 | 2.1214 | 1.9545 | 1.1412 | 1.1568 | 1.4853 | 1.4924 | 1.3211 | 2.6542 | 0.287 | [результат](results/V323/run_status.json) |
| V314 | -0.085076 | -0.009919% к V309 | завершён | Динамический Massey с временным затуханием | 0.9508 | 0.8525 | 2.1211 | 1.9539 | 1.1417 | 1.1566 | 1.4849 | 1.4917 | 1.3226 | 2.6546 | 0.225 | [результат](results/V314/run_status.json) |
| V315 | -0.086377 | -0.011229% к V309 | завершён | Совместная оценка рейтингов по нескольким показателям | 0.9508 | 0.8525 | 2.1211 | 1.9540 | 1.1418 | 1.1566 | 1.4847 | 1.4916 | 1.3228 | 2.6548 | 0.182 | [результат](results/V315/run_status.json) |
| V308 | -0.094739 | +0.029612% к V307 | завершён | Mean calibration | 0.9505 | 0.8527 | 2.1215 | 1.9546 | 1.1415 | 1.1567 | 1.4855 | 1.4922 | 1.3227 | 2.6545 | 0.113 | [результат](results/V308/run_status.json) |
| V320 | -0.097086 | -0.030824% к V317 | завершён | Скрытая атакующая активность команды | 0.9505 | 0.8529 | 2.1221 | 1.9545 | 1.1412 | 1.1570 | 1.4858 | 1.4920 | 1.3220 | 2.6544 | 0.257 | [результат](results/V320/run_status.json) |
| V319 | -0.099368 | -0.033223% к V317 | завершён | Совместная модель голов, xG и ударов | 0.9505 | 0.8527 | 2.1218 | 1.9547 | 1.1414 | 1.1566 | 1.4863 | 1.4926 | 1.3219 | 2.6547 | 0.218 | [результат](results/V319/run_status.json) |
| V313 | -0.100138 | -0.024763% к V309 | завершён | Massey по угловым | 0.9506 | 0.8528 | 2.1222 | 1.9545 | 1.1413 | 1.1570 | 1.4860 | 1.4921 | 1.3220 | 2.6545 | 0.179 | [результат](results/V313/run_status.json) |
| V414R1 | -0.104580 | -0.081246% к V407 | частично | Feature retraining only: noFeed, coverage, sideNeutral | 0.9503 | 0.8523 | 2.1215 | 1.9540 | 1.1417 | 1.1586 | 1.4856 | 1.4919 | 1.3226 | 2.6550 | 585.255 | [результат](results/V414R1/run_status.json) |
| V333 | -0.109081 | -0.042728% к V321 | завершён | Nested architecture pool and drop-one tests | 0.9524 | 0.8540 | 2.1227 | 1.9559 | 1.1401 | 1.1549 | 1.4847 | 1.4919 | 1.3226 | 2.6546 | 2.222 | [результат](results/V333/run_status.json) |
| V318 | -0.110344 | -0.044019% к V317 | завершён | Совместная модель угловых и ударов | 0.9506 | 0.8523 | 2.1215 | 1.9544 | 1.1420 | 1.1584 | 1.4856 | 1.4921 | 1.3229 | 2.6540 | 0.260 | [результат](results/V318/run_status.json) |
| V312 | -0.110411 | -0.034913% к V309 | завершён | Massey по shots и sot | 0.9514 | 0.8529 | 2.1226 | 1.9538 | 1.1408 | 1.1576 | 1.4848 | 1.4922 | 1.3229 | 2.6552 | 0.205 | [результат](results/V312/run_status.json) |
| V410 | -0.111911 | -0.088560% к V407 | частично | Full retraining: tempo, tempoLeague, interaction | 0.9501 | 0.8521 | 2.1220 | 1.9550 | 1.1414 | 1.1580 | 1.4868 | 1.4928 | 1.3224 | 2.6549 | 918.434 | [результат](results/V410/run_status.json) |
| V410R1 | -0.111911 | -0.088560% к V407 | частично | Feature retraining only: tempo, tempoLeague, interaction | 0.9501 | 0.8521 | 2.1220 | 1.9550 | 1.1414 | 1.1580 | 1.4868 | 1.4928 | 1.3224 | 2.6549 | 703.948 | [результат](results/V410R1/run_status.json) |
| V413R1 | -0.113635 | -0.090241% к V407 | частично | Feature retraining only: withoutCoverage, reliability, shrinkage | 0.9506 | 0.8524 | 2.1215 | 1.9542 | 1.1421 | 1.1584 | 1.4856 | 1.4924 | 1.3228 | 2.6541 | 706.667 | [результат](results/V413R1/run_status.json) |
| R11B | -0.116687 | — | архив · время событий | R11 without CatBoost (post hoc); previous quarter; 3h; variant=without_catboost | 0.9504 | 0.8523 | 2.1216 | 1.9545 | 1.1420 | 1.1583 | 1.4856 | 1.4930 | 1.3228 | 2.6543 | 0.117 | [результат](results/R11B/run_status.json) |
| E029 | -0.116687 | — | архив · время событий | R11B stress audit; reference replay; 3h; variant=replay | 0.9504 | 0.8523 | 2.1216 | 1.9545 | 1.1420 | 1.1583 | 1.4856 | 1.4930 | 1.3228 | 2.6543 | 441.317 | [результат](results/E029/run_status.json) |
| V311 | -0.121097 | -0.045602% к V309 | завершён | Massey по xG | 0.9514 | 0.8528 | 2.1228 | 1.9541 | 1.1408 | 1.1579 | 1.4853 | 1.4926 | 1.3229 | 2.6551 | 0.289 | [результат](results/V311/run_status.json) |
| R11 | -0.123417 | — | архив · время событий | Fixed OOF ensemble; previous quarter; 3h; variant=weighted | 0.9515 | 0.8530 | 2.1228 | 1.9553 | 1.1415 | 1.1573 | 1.4851 | 1.4925 | 1.3229 | 2.6537 | 105.820 | [результат](results/R11/run_status.json) |
| V307 | -0.124492 | +0.000017% к R11C | завершён | Ten losses | 0.9513 | 0.8530 | 2.1225 | 1.9546 | 1.1413 | 1.1571 | 1.4864 | 1.4927 | 1.3225 | 2.6551 | 0.912 | [результат](results/V307/run_status.json) |
| R11C | -0.124556 | +0.315925% к R04 | завершён | R11B with corrected Feed1 timestamps | 0.9506 | 0.8523 | 2.1218 | 1.9547 | 1.1420 | 1.1584 | 1.4863 | 1.4926 | 1.3229 | 2.6547 | 242.603 | [результат](results/R11C/run_status.json) |
| E029C | -0.124556 | +0.000000% к R11C | завершён | R11C stress audit; reference replay; 3h; variant=replay | 0.9506 | 0.8523 | 2.1218 | 1.9547 | 1.1420 | 1.1584 | 1.4863 | 1.4926 | 1.3229 | 2.6547 | 459.605 | [результат](results/E029C/run_status.json) |
| V303A | -0.124556 | +0.000000% к R11C | завершён | full | 0.9506 | 0.8523 | 2.1218 | 1.9547 | 1.1420 | 1.1584 | 1.4863 | 1.4926 | 1.3229 | 2.6547 | 325.552 | [результат](results/V303A/run_status.json) |
| V414 | -0.124556 | -0.101158% к V407 | частично | Full retraining: noFeed, coverage, sideNeutral | 0.9506 | 0.8523 | 2.1218 | 1.9547 | 1.1420 | 1.1584 | 1.4863 | 1.4926 | 1.3229 | 2.6547 | 495.119 | [результат](results/V414/run_status.json) |
| V413 | -0.124589 | -0.101190% к V407 | частично | Full retraining: coverage, reliability, shrinkage | 0.9506 | 0.8523 | 2.1218 | 1.9547 | 1.1420 | 1.1584 | 1.4863 | 1.4926 | 1.3229 | 2.6547 | 706.308 | [результат](results/V413/run_status.json) |
| V303G | -0.124678 | -0.000095% к R11C | завершён | Architecture weights aligned by name | 0.9530 | 0.8545 | 2.1231 | 1.9565 | 1.1400 | 1.1547 | 1.4847 | 1.4921 | 1.3227 | 2.6546 | 0.183 | [результат](results/V303G/run_status.json) |
| V330 | -0.128133 | -0.061819% к V321 | завершён | Кластеризация игровых стилей | 0.9506 | 0.8523 | 2.1226 | 1.9550 | 1.1419 | 1.1581 | 1.4865 | 1.4929 | 1.3226 | 2.6547 | 1.008 | [результат](results/V330/run_status.json) |
| V504 | -0.128294 | — | источник заблокирован | Five unverified channel groups alone, union, and leave-one-out retraining | 0.9507 | 0.8527 | 2.1213 | 1.9549 | 1.1422 | 1.1585 | 1.4853 | 1.4929 | 1.3230 | 2.6548 | 4483.351 | [результат](results/V504/run_status.json) |
| V606 | -0.128294 | -0.128303% к V605 | завершён | Unused stat channel groups alone, union, and leave-one-out under admitted availability | 0.9507 | 0.8527 | 2.1213 | 1.9549 | 1.1422 | 1.1585 | 1.4853 | 1.4929 | 1.3230 | 2.6548 | 1.901 | [результат](results/V606/run_status.json) |
| V310 | -0.131258 | -0.055756% к V309 | завершён | Target-specific components | 0.9506 | 0.8523 | 2.1218 | 1.9554 | 1.1420 | 1.1584 | 1.4863 | 1.4931 | 1.3229 | 2.6547 | 0.244 | [результат](results/V310/run_status.json) |
| V329 | -0.133378 | -0.067177% к V321 | завершён | Интенсивность событий и темп игры | 0.9507 | 0.8526 | 2.1212 | 1.9549 | 1.1422 | 1.1585 | 1.4858 | 1.4934 | 1.3231 | 2.6547 | 0.289 | [результат](results/V329/run_status.json) |
| V324 | -0.133397 | -0.066933% к V321 | завершён | Согласование прогнозов сторон и тоталов | 0.9517 | 0.8535 | 2.1227 | 1.9549 | 1.1413 | 1.1574 | 1.4861 | 1.4917 | 1.3232 | 2.6540 | 0.310 | [результат](results/V324/run_status.json) |
| V331 | -0.135206 | -0.068882% к V321 | завершён | Согласование сигналов трёх провайдеров | 0.9516 | 0.8537 | 2.1217 | 1.9551 | 1.1418 | 1.1569 | 1.4869 | 1.4922 | 1.3225 | 2.6544 | 0.920 | [результат](results/V331/run_status.json) |
| V325 | -0.136144 | -0.069823% к V321 | завершён | Модели с учётом полноты статистики | 0.9509 | 0.8519 | 2.1220 | 1.9548 | 1.1425 | 1.1593 | 1.4852 | 1.4933 | 1.3236 | 2.6537 | 0.199 | [результат](results/V325/run_status.json) |
| V303 | -0.136435 | -0.011880% к R11C | завершён | noFeed, plain, freq, full | 0.9508 | 0.8524 | 2.1214 | 1.9547 | 1.1422 | 1.1587 | 1.4866 | 1.4925 | 1.3233 | 2.6552 | 491.160 | [результат](results/V303/run_status.json) |
| V326 | -0.139813 | -0.073226% к V321 | завершён | Оценка надёжности исторических показателей | 0.9515 | 0.8531 | 2.1230 | 1.9541 | 1.1413 | 1.1584 | 1.4857 | 1.4929 | 1.3231 | 2.6551 | 0.360 | [результат](results/V326/run_status.json) |
| V328 | -0.144971 | -0.078729% к V321 | завершён | Динамические событийные рейтинги | 0.9513 | 0.8530 | 2.1223 | 1.9546 | 1.1425 | 1.1578 | 1.4874 | 1.4923 | 1.3225 | 2.6549 | 0.536 | [результат](results/V328/run_status.json) |
| V327 | -0.164192 | -0.097967% к V321 | завершён | Раздельные событийные профили команд и соперников | 0.9506 | 0.8529 | 2.1234 | 1.9570 | 1.1424 | 1.1577 | 1.4881 | 1.4936 | 1.3218 | 2.6565 | 0.677 | [результат](results/V327/run_status.json) |
| R10 | -0.197139 | — | архив · время событий | R06 inputs, quarterly search; 8 per family, 3 seeds; 3h; variant=glm_blend | 0.9492 | 0.8535 | 2.1223 | 1.9551 | 1.1477 | 1.1563 | 1.4889 | 1.4941 | 1.3237 | 2.6554 | 1099.435 | [результат](results/R10/run_status.json) |
| V305 | -0.198096 | -0.073697% к R11C | завершён | statistics, ratings, dynamic, context | 0.9508 | 0.8521 | 2.1237 | 1.9562 | 1.1432 | 1.1594 | 1.4887 | 1.4952 | 1.3232 | 2.6550 | 830.744 | [результат](results/V305/run_status.json) |
| R08 | -0.264585 | — | архив · время событий | R06 inputs, Poisson + median; E013 fixed; 3h; variant=blend | 0.9530 | 0.8556 | 2.1235 | 1.9563 | 1.1440 | 1.1566 | 1.4868 | 1.4986 | 1.3239 | 2.6564 | 230.327 | [результат](results/R08/run_status.json) |
| R06 | -0.396422 | — | архив · время событий | R05 + goal quality; E013 fixed; 3h; variant=adjusted | 0.9595 | 0.8620 | 2.1301 | 1.9633 | 1.1398 | 1.1521 | 1.4840 | 1.4965 | 1.3263 | 2.6598 | 209.578 | [результат](results/R06/run_status.json) |
| R09 | -0.396422 | — | архив · время событий | B and R06 inputs, Poisson families; E026 fixed; 3h; variant=rich_hist | 0.9595 | 0.8620 | 2.1301 | 1.9633 | 1.1398 | 1.1521 | 1.4840 | 1.4965 | 1.3263 | 2.6598 | 721.898 | [результат](results/R09/run_status.json) |
| R05 | -0.413135 | — | архив · время событий | R04 + Feed1; E013 fixed; 3h; variant=frequency | 0.9601 | 0.8620 | 2.1301 | 1.9633 | 1.1401 | 1.1529 | 1.4840 | 1.4965 | 1.3263 | 2.6598 | 442.899 | [результат](results/R05/run_status.json) |
| R04 | -0.444812 | — | отклонён | R02 + Pi, Berrar adaptation, PageRank, Massey; E013 fixed; 3h; monthly graph snapshots | 0.9605 | 0.8624 | 2.1299 | 1.9645 | 1.1405 | 1.1528 | 1.4853 | 1.4958 | 1.3272 | 2.6612 | 894.334 | [результат](results/R04/run_status.json) |
| R07 | -0.455180 | — | архив · время событий | R06 goals + corner total/share; E013 fixed; 3h; variant=split | 0.9595 | 0.8620 | 2.1342 | 1.9655 | 1.1398 | 1.1521 | 1.4873 | 1.4962 | 1.3263 | 2.6618 | 169.897 | [результат](results/R07/run_status.json) |
| V512R2 | -0.660027 | -0.636383% к V417S1 | завершён | Result-only total/share goals and corners with matched independent-side control | 0.9467 | 0.8526 | 2.1506 | 1.9777 | 1.1430 | 1.1561 | 1.5084 | 1.5167 | 1.3202 | 2.6655 | 61.465 | [результат](results/V512R2/run_status.json) |
| R02 | -0.693355 | — | отклонён | E013 + coverage + stats + dynamic + context (BPSDC); E013 fixed; 3h; stats sensitivity 24h | 0.9617 | 0.8636 | 2.1369 | 1.9690 | 1.1449 | 1.1567 | 1.4927 | 1.5016 | 1.3269 | 2.6630 | 786.868 | [результат](results/R02/run_status.json) |
| V332 | -0.779908 | -0.713734% к V321 | завершён | Poisson GLM, HistGBDT and CatBoost OOF corrections | 0.9596 | 0.8627 | 2.1342 | 1.9696 | 1.1454 | 1.1610 | 1.4952 | 1.5053 | 1.3293 | 2.6702 | 12.280 | [результат](results/V332/run_status.json) |
| E016R1 | -0.915079 | — | отклонён | E013 + statistic histories; best=all; EWMA90; shrinkage 10/50; delay=3h; seed=42 | 0.9647 | 0.8645 | 2.1426 | 1.9714 | 1.1502 | 1.1581 | 1.5007 | 1.5062 | 1.3264 | 2.6634 | 437.898 | [результат](results/E016R1/run_status.json) |
| V505R1 | -0.942242 | -0.923552% к V517 | завершён | R1: attack-defense interactions additive vs pairs vs nonlinear (column filter fixed) | 0.9611 | 0.8626 | 2.1408 | 1.9688 | 1.1534 | 1.1597 | 1.5063 | 1.5082 | 1.3288 | 2.6625 | 127.229 | [результат](results/V505R1/run_status.json) |
| E017B | -1.019142 | — | отклонён | E013 + season + context strength; best=strength; EWMA90; season shrinkage 5; opposition 90d; delay=3h; seed=42 | 0.9665 | 0.8648 | 2.1426 | 1.9710 | 1.1527 | 1.1609 | 1.5018 | 1.5095 | 1.3285 | 2.6611 | 407.153 | [результат](results/E017B/run_status.json) |
| E015R1 | -1.042689 | — | отклонён | E013 + score-driven attack/defence; best=step08_half180; fixed steps; seed=42 | 0.9679 | 0.8662 | 2.1414 | 1.9697 | 1.1545 | 1.1617 | 1.4999 | 1.5080 | 1.3294 | 2.6604 | 283.067 | [результат](results/E015R1/run_status.json) |
| E019 | -1.069064 | — | архив · время событий | E013 + neutral event profiles; best=feed1_support500; top20/50, support500, MI20, side20; delay=3h; seed=42 | 0.9667 | 0.8661 | 2.1452 | 1.9708 | 1.1531 | 1.1613 | 1.5036 | 1.5098 | 1.3283 | 2.6616 | 1597.000 | [результат](results/E019/run_status.json) |
| E017 | -1.075298 | — | отклонён | E013 + match context; best=season; EWMA90; season/h2h shrinkage 5; delay=3h; seed=42 | 0.9664 | 0.8652 | 2.1449 | 1.9703 | 1.1528 | 1.1619 | 1.5051 | 1.5103 | 1.3288 | 2.6629 | 396.692 | [результат](results/E017/run_status.json) |
| E028R01 | -1.103774 | — | отклонён | Residual and ensemble; best=weighted; 3 OOF months; simplex weights; seed=42; delay=3h | 0.9684 | 0.8665 | 2.1439 | 1.9707 | 1.1557 | 1.1625 | 1.5025 | 1.5095 | 1.3287 | 2.6591 | 410.858 | [результат](results/E028R01/run_status.json) |
| E028 | -1.104431 | — | отклонён | Residual and ensemble; best=weighted; 3 OOF months; simplex weights; seed=42; delay=3h | 0.9684 | 0.8665 | 2.1439 | 1.9707 | 1.1557 | 1.1625 | 1.5026 | 1.5095 | 1.3287 | 2.6592 | 259.892 | [результат](results/E028/run_status.json) |
| E021 | -1.171470 | — | архив · время событий | E013 + frequency/time + sequences; best=feed1_bigrams; support=100; top30; SVD8; seed=42; delay=3h | 0.9670 | 0.8665 | 2.1470 | 1.9714 | 1.1555 | 1.1623 | 1.5069 | 1.5126 | 1.3291 | 2.6630 | 850.857 | [результат](results/E021/run_status.json) |
| E023 | -1.180638 | — | отклонён | Corner features; best=adjusted; half-lives 30/90/365; shrinkage=10; delay=3h; seed=42 | 0.9689 | 0.8666 | 2.1460 | 1.9718 | 1.1559 | 1.1619 | 1.5059 | 1.5114 | 1.3296 | 2.6637 | 127.419 | [результат](results/E023/run_status.json) |
| E022 | -1.199186 | — | архив · время событий | Provider fusion; best=late; top20 per feed; equal late fusion; delay=3h; seed=42 | 0.9681 | 0.8675 | 2.1469 | 1.9721 | 1.1559 | 1.1629 | 1.5070 | 1.5131 | 1.3285 | 2.6613 | 401.621 | [результат](results/E022/run_status.json) |
| E020 | -1.204052 | — | архив · время событий | E013 + frequency + temporal/spatial; best=feed1_time; top20 frequency; 15-minute bins; top5 interaction codes; delay=3h; seed=42 | 0.9678 | 0.8672 | 2.1475 | 1.9715 | 1.1564 | 1.1630 | 1.5077 | 1.5127 | 1.3288 | 2.6618 | 519.052 | [результат](results/E020/run_status.json) |
| E018 | -1.221980 | — | отклонён | E013; population adaptation; best=pooled; EWMA90; weight shrinkage 50; pooling 500; delay=3h; seed=42 | 0.9681 | 0.8674 | 2.1475 | 1.9754 | 1.1552 | 1.1626 | 1.5068 | 1.5129 | 1.3293 | 2.6637 | 430.522 | [результат](results/E018/run_status.json) |
| V516 | -1.233568 | -1.214095% к V508W | завершён | Result-only Poisson learner families with matched iteration budgets | 0.9637 | 0.8652 | 2.1475 | 1.9708 | 1.1604 | 1.1689 | 1.5115 | 1.5143 | 1.3269 | 2.6599 | 83.698 | [результат](results/V516/run_status.json) |
| V507R4 | -1.234757 | -1.216339% к V517 | частично | Multi-task goals with fractional xG quasi-deviance and shots | 0.9645 | 0.8642 | 2.1475 | 1.9714 | 1.1608 | 1.1653 | 1.5107 | 1.5125 | 1.3322 | 2.6614 | 1112.266 | [результат](results/V507R4/run_status.json) |
| V607 | -1.234757 | -1.236308% к V605 | завершён | Multitask goals with fractional xG quasi-deviance and shots under admitted availability | 0.9645 | 0.8642 | 2.1475 | 1.9714 | 1.1608 | 1.1653 | 1.5107 | 1.5125 | 1.3322 | 2.6614 | 0.047 | [результат](results/V607/run_status.json) |
| E026B | -1.237318 | — | отклонён | Family extensions; best=gam; GAM hinges; Tweedie 1.5; shared Hist; corner CatBoost; seed=42; delay=3h | 0.9637 | 0.8653 | 2.1476 | 1.9708 | 1.1604 | 1.1689 | 1.5116 | 1.5142 | 1.3270 | 2.6600 | 93.358 | [результат](results/E026B/run_status.json) |
| V518 | -1.251271 | -1.230050% к V517 | завершён | Temporal feature selection and budget curves on inner windows | 0.9691 | 0.8669 | 2.1511 | 1.9706 | 1.1563 | 1.1629 | 1.5074 | 1.5138 | 1.3304 | 2.6644 | 330.496 | [результат](results/V518/run_status.json) |
| E026 | -1.260554 | — | отклонён | Learner families; best=rich_hist; fixed 120 rounds; seed=42; delay=3h | 0.9690 | 0.8683 | 2.1481 | 1.9723 | 1.1571 | 1.1636 | 1.5084 | 1.5136 | 1.3292 | 2.6616 | 155.016 | [результат](results/E026/run_status.json) |
| E027 | -1.265505 | — | отклонён | Temporal HPO; best=selected; 8 configs/family; 3 inner months; seed=42; delay=3h | 0.9684 | 0.8660 | 2.1499 | 1.9749 | 1.1571 | 1.1634 | 1.5076 | 1.5152 | 1.3295 | 2.6645 | 1189.626 | [результат](results/E027/run_status.json) |
| E027R01 | -1.265505 | — | отклонён | Temporal HPO; best=selected; 8 configs/family; 3 inner months; seed=42; delay=3h | 0.9684 | 0.8660 | 2.1499 | 1.9749 | 1.1571 | 1.1634 | 1.5076 | 1.5152 | 1.3295 | 2.6645 | 1362.436 | [результат](results/E027R01/run_status.json) |
| E013 | -1.265632 | — | завершён | E005 + EWMA90 + margin Elo; E005 shallow_15; Elo K20 home60 scale400 cap2; seed42 | 0.9690 | 0.8683 | 2.1471 | 1.9734 | 1.1571 | 1.1636 | 1.5075 | 1.5145 | 1.3292 | 2.6627 | 282.218 | [результат](results/E013/summary.json) |
| E024 | -1.265632 | — | отклонён | Corner total/share; best=independent_pairs; Poisson total; weighted binomial share; C=0.1; delay=3h; seed=42 | 0.9690 | 0.8683 | 2.1471 | 1.9734 | 1.1571 | 1.1636 | 1.5075 | 1.5145 | 1.3292 | 2.6627 | 49.020 | [результат](results/E024/run_status.json) |
| V503R2 | -1.302119 | -1.283455% к V517 | завершён | Presence indicators vs numeric history values on identical rows | 0.9656 | 0.8646 | 2.1496 | 1.9732 | 1.1594 | 1.1656 | 1.5132 | 1.5161 | 1.3322 | 2.6613 | 79.375 | [результат](results/V503R2/run_status.json) |
| V515R1 | -1.311147 | -1.292430% к V517 | завершён | Sequence rhythm features: streaks, intervals, pressure, provider shutoff | 0.9646 | 0.8649 | 2.1484 | 1.9722 | 1.1617 | 1.1693 | 1.5118 | 1.5143 | 1.3317 | 2.6619 | 135.044 | [результат](results/V515R1/run_status.json) |
| E025 | -1.323896 | — | отклонён | Count distributions; best=glm_nb; matched Poisson/NB2; ridge=0.01/20; delay=3h; seed=42 | 0.9690 | 0.8683 | 2.1501 | 1.9732 | 1.1571 | 1.1636 | 1.5134 | 1.5159 | 1.3292 | 2.6615 | 45.378 | [результат](results/E025/run_status.json) |
| E012S24 | -1.538315 | — | завершён | E005 plus selected shrunk team EWMA; half-lives 30/90/365; k=10; selected 90/90/30 days; random_state=42 | 0.9743 | 0.8674 | 2.1488 | 1.9772 | 1.1666 | 1.1678 | 1.5135 | 1.5198 | 1.3295 | 2.6630 | 544.503 | [результат](results/E012S24/run_status.json) |
| E012S24R01 | -1.538315 | — | завершён | E005 plus selected shrunk team EWMA; delay=24h; EWMA=['ewma_90', 'ewma_90', 'ewma_30']; seed=42 | 0.9743 | 0.8674 | 2.1488 | 1.9772 | 1.1666 | 1.1678 | 1.5135 | 1.5198 | 1.3295 | 2.6630 | 665.060 | [результат](results/E012S24R01/run_status.json) |
| E012 | -1.593333 | — | завершён | E005 plus selected shrunk team EWMA; half-lives 30/90/365; k=10; selected 90/90/30 days; random_state=42 | 0.9744 | 0.8689 | 2.1517 | 1.9781 | 1.1664 | 1.1680 | 1.5138 | 1.5201 | 1.3305 | 2.6652 | 538.327 | [результат](results/E012/run_status.json) |
| E012R01 | -1.593333 | — | завершён | E005 plus selected shrunk team EWMA; delay=3h; EWMA=['ewma_90', 'ewma_90', 'ewma_30']; seed=42 | 0.9744 | 0.8689 | 2.1517 | 1.9781 | 1.1664 | 1.1680 | 1.5138 | 1.5201 | 1.3305 | 2.6652 | 706.991 | [результат](results/E012R01/run_status.json) |
| E009 | -2.166083 | — | завершён | best_validated_components; E005/E006 blend; selected weight_e006=0.75; grid=[0.0,0.25,0.5,0.75,1.0] | 0.9804 | 0.8706 | 2.1652 | 1.9903 | 1.1753 | 1.1747 | 1.5290 | 1.5380 | 1.3311 | 2.6649 | 421.855 | [результат](results/E009/metrics.json) |
| E006 | -2.179570 | — | завершён | base_plus_lagged_event_profiles; E005 shallow_15; feed1 top-20 neutral codes; min_train_matches=500 | 0.9799 | 0.8708 | 2.1653 | 1.9908 | 1.1753 | 1.1758 | 1.5294 | 1.5385 | 1.3309 | 2.6649 | 396.885 | [результат](results/E006/metrics.json) |
| E012A | -2.222384 | — | завершён | E005 plus 8 expanding-shrunk team rates; k=10; random_state=42; E005 shallow_15 | 0.9809 | 0.8715 | 2.1655 | 1.9897 | 1.1767 | 1.1752 | 1.5306 | 1.5382 | 1.3321 | 2.6669 | 186.988 | [результат](results/E012A/run_status.json) |
| E005 | -2.251130 | — | завершён | compact_point_in_time_tabular; {"l2_regularization": 1.0, "learning_rate": 0.08, "max_iter": 120, "max_leaf_nodes": 15, "min_samples_leaf": 100} | 0.9815 | 0.8715 | 2.1669 | 1.9903 | 1.1769 | 1.1753 | 1.5306 | 1.5387 | 1.3325 | 2.6676 | 241.390 | [результат](results/E005/metrics.json) |
| E008 | -2.251130 | — | отклонён | compact_point_in_time_tabular; Poisson GBDT shallow_15; sequential versus cutoff-frozen state | 0.9815 | 0.8715 | 2.1669 | 1.9903 | 1.1769 | 1.1753 | 1.5306 | 1.5387 | 1.3325 | 2.6676 | 231.039 | [результат](results/E008/metrics.json) |
| E004 | -2.475077 | — | завершён | team_league_venue_rates; alpha=0.1; variant=venue_decay_90 | 0.9847 | 0.8697 | 2.1657 | 1.9933 | 1.1827 | 1.1839 | 1.5337 | 1.5397 | 1.3391 | 2.6673 | 253.805 | [результат](results/E004/metrics.json) |
| E007 | -2.478317 | — | отклонён | corner_base_features; NB2 corners; alpha=0.1; l2=1.0; max_iter=100 | 0.9815 | 0.8715 | 2.1731 | 1.9979 | 1.1769 | 1.1753 | 1.5413 | 1.5467 | 1.3325 | 2.6765 | 264.977 | [результат](results/E007/metrics.json) |
| E003 | -2.799319 | — | завершён | point_in_time_team_league_rates; selected alpha=0.1; grid=[0.01, 0.1, 1.0] | 0.9851 | 0.8717 | 2.1704 | 1.9968 | 1.1892 | 1.1895 | 1.5410 | 1.5451 | 1.3441 | 2.6746 | 195.338 | [результат](results/E003/metrics.json) |
| E014R1 | -3.483967 | — | отклонён | joint team attack/defence; league and season; ridge=20; variant=decay_365 | 0.9843 | 0.8818 | 2.1860 | 2.0097 | 1.1919 | 1.1955 | 1.5637 | 1.5632 | 1.3387 | 2.7077 | 32.358 | [результат](results/E014R1/run_status.json) |
| E002 | -4.790329 | — | завершён | team_for_against_expanding; selected shrinkage=10.0; grid=[1.0, 3.0, 5.0, 10.0, 20.0] | 0.9904 | 0.9208 | 2.1790 | 2.0617 | 1.2160 | 1.2178 | 1.5862 | 1.5879 | 1.3377 | 2.6652 | 165.798 | [результат](results/E002/metrics.json) |
| E002S24 | -4.791079 | — | завершён | team_for_against_expanding; registered k=10; availability lag=24h | 0.9904 | 0.9208 | 2.1789 | 2.0616 | 1.2161 | 1.2178 | 1.5861 | 1.5879 | 1.3377 | 2.6654 | 165.844 | [результат](results/E002S24/metrics.json) |
| E001 | -7.173111 | — | завершён | league_priors; none | 1.0297 | 0.9000 | 2.2564 | 2.0684 | 1.2589 | 1.2563 | 1.6751 | 1.6415 | 1.3433 | 2.6926 | 159.279 | [результат](results/E001/metrics.json) |
| V510 | -23.585039 | -23.557491% к V517 | завершён | State-space goal and corner intensities: independent vs bivariate EKF | 1.1312 | 0.9924 | 2.5372 | 2.3175 | 1.4210 | 1.3856 | 2.0565 | 1.9949 | 1.5405 | 3.4040 | 1602.455 | [результат](results/V510/run_status.json) |

### Регистрации без метрик F1–F3

Воспроизводимость, аудиты доступности, протоколы, заблокированные источники,
решения о выпуске и failed-запуски. Метрики по контракту не измерялись.

| Эксперимент | Статус | Назначение | Время, с | Артефакт |
|---|---|---|---:|---|
| E000 | завершён | employer_notebook_baseline | 2.506 | [результат](results/E000/run_status.json) |
| E010 | источник заблокирован | base_plus_external_snapshot | — | [результат](results/E010/run_status.json) |
| E011 | завершён | historical replay | 498.851 | [результат](results/E011/summary.json) |
| E014 | ошибка | joint attack/defence | — | [результат](results/E014/run_status.json) |
| E015 | ошибка | score-driven states | — | [результат](results/E015/run_status.json) |
| R03 | завершён | Feed1–3 count dictionary, diagnostic only | 5.934 | [результат](results/R03/run_status.json) |
| E030 | завершён | Offline F3 replay x2 and synthetic schema | 213.096 | [результат](results/E030/run_status.json) |
| E031 | нет независимой выборки | H2 independence review | — | [результат](results/E031/run_status.json) |
| V301 | завершён | R11C replay +3h, 29090 matches, exact forecasts and weights | 249.867 | [результат](results/V301/run_status.json) |
| V302 | завершён | UTC ms/us/ns and independent counts Feed1–3 | 56.929 | [результат](results/V302/run_status.json) |
| V303B | завершён | Architecture comparison B | 0.252 | [результат](results/V303B/run_status.json) |
| V303C | завершён | Architecture comparison C | 0.260 | [результат](results/V303C/run_status.json) |
| V303D | завершён | Architecture comparison D | 0.268 | [результат](results/V303D/run_status.json) |
| V303E | завершён | Architecture comparison E | 0.275 | [результат](results/V303E/run_status.json) |
| V303F | завершён | Architecture comparison F | 0.282 | [результат](results/V303F/run_status.json) |
| V303G0 | ошибка | Fixed component pools with OOF stacking | 0.161 | [результат](results/V303G0/run_status.json) |
| V303H0 | ошибка | Research shortlist | 0.242 | [результат](results/V303H0/run_status.json) |
| V303H | завершён | Research shortlist | 0.274 | [результат](results/V303H/run_status.json) |
| V304 | завершён | Delay sensitivity only | 804.377 | [результат](results/V304/run_status.json) |
| V306 | завершён | Conditional bias and median removal | 0.414 | [результат](results/V306/run_status.json) |
| V334 | источник заблокирован | E010 LaLiga calendar: no verified pre-kickoff snapshot | — | [результат](results/V334/run_status.json) |
| V335 | завершён | F3 locked pair replay, reserve and file loss | 858.730 | [результат](results/V335/run_status.json) |
| V336 | нет независимой выборки | No independent holdout; no external evaluation | — | [результат](results/V336/run_status.json) |
| V401 | завершён | raw replay of V321 | 409.515 | [результат](results/V401/run_status.json) |
| V402 | завершён | registry and ranking audit | 0.068 | [результат](results/V402/run_status.json) |
| V403 | завершён | shared nested OOF for V309/V317/V321/V322 | 1.223 | [результат](results/V403/run_status.json) |
| V415 | проверка недействительна | 3h/24h registered sensitivity audit | 0.001 | [результат](results/V415/run_status.json) |
| V416 | проверка недействительна | one-block simplification audit | 0.000 | [результат](results/V416/run_status.json) |
| V417 | проверка недействительна | clean replay and artifact integrity | 0.707 | [результат](results/V417/run_status.json) |
| V418 | источник заблокирован | release decision and independent evaluation | 0.000 | [результат](results/V418/run_status.json) |
| V417M1 | завершён | saved V403 meta ensemble replay | 0.165 | [результат](results/V417M1/run_status.json) |
| V417RAW1 | ошибка | raw V407 replay | — | [результат](results/V417RAW1/run_status.json) |
| V417RAW2 | ошибка | raw V407 replay | — | [результат](results/V417RAW2/run_status.json) |
| V417N1 | завершён | meta weight sensitivity | 1.878 | [результат](results/V417N1/run_status.json) |
| V417S2 | завершён | numerical stability of optimizer steps | 5.531 | [результат](results/V417S2/run_status.json) |
| V417RAW3 | завершён | raw data V407 replay | 304.920 | [результат](results/V417RAW3/run_status.json) |
| V417RAW4 | завершён | raw data V407 replay | 306.622 | [результат](results/V417RAW4/run_status.json) |
| V417RES1 | завершён | simplified model V321 replay | 109.238 | [результат](results/V417RES1/run_status.json) |
| V417RES2 | завершён | simplified model V321 replay | 111.187 | [результат](results/V417RES2/run_status.json) |
| V417OUT1 | завершён | simplified model V321 replay | 83.350 | [результат](results/V417OUT1/run_status.json) |
| V416F1 | ошибка | Feed1 removal | — | [результат](results/V416F1/run_status.json) |
| V501 | ошибка | leader and ranking audit | 0.110 | [результат](results/V501/run_status.json) |
| V502 | источник заблокирован | coverage by league month field side | 15.791 | [результат](results/V502/run_status.json) |
| V512 | ошибка | result-only total/share | — | [результат](results/V512/run_status.json) |
| V512R1 | ошибка | result-only total/share | — | [результат](results/V512R1/run_status.json) |
| V503R1 | ошибка | presence vs numeric encodings | — | [результат](results/V503R1/run_status.json) |
| V505 | ошибка | attack-defense interactions | — | [результат](results/V505/run_status.json) |
| V507 | ошибка | goals xg shots multitask | — | [результат](results/V507/run_status.json) |
| V507R1 | ошибка | goals xg shots multitask | — | [результат](results/V507R1/run_status.json) |
| V514 | завершён | feed verification with train-only vocab | 57.308 | [результат](results/V514/run_status.json) |
| V507R2 | ошибка | goals xg shots multitask | — | [результат](results/V507R2/run_status.json) |
| V515 | ошибка | sequence rhythm features | — | [результат](results/V515/run_status.json) |
| V522 | источник заблокирован | external calendar intervals (E010) | — | [результат](results/V522/run_status.json) |
| V507R3 | ошибка | goals xg shots multitask | — | [результат](results/V507R3/run_status.json) |
| V525 | завершён | release decision | — | [результат](results/V525/run_status.json) |
| V601 | завершён | Owner availability contract (match-end) | — | [результат](results/V601/run_status.json) |
| V602 | завершён | Availability ledger: 32 stat fields + feeds admitted | — | [результат](results/V602/run_status.json) |
| V611 | источник заблокирован | external prematch snapshot (E010) | — | [результат](results/V611/run_status.json) |
| V608 | завершён | pressure proxies from tbox,f3e,acrs,pas,poss | 0.095 | [результат](results/V608/run_status.json) |
| V610 | завершён | code/zone transition stability by fold, side, league | 231.822 | [результат](results/V610/run_status.json) |
| V604 | завершён | frozen V605.fixed_blend full pipeline | 707.528 | [результат](results/V604/run_status.json) |
| V612 | завершён | release decision | 717.500 | [результат](results/V612/run_status.json) |
| V603 | завершён | December one-shot evaluation protocol (pre-registered) | — | [результат](results/V603/run_status.json) |
| V614 | завершён | retro paired bootstrap vs current leader | 0.238 | [результат](results/V614/run_status.json) |
<!-- experiments-table-end -->

**R01 завершён.** Для анализа использовать E012R01, E012S24R01, E027R01 и E028R01 вместо исторических строк. Внешние маски совпали. [Аудит](../docs/leakage_audit.md).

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
