# Исследовательские гипотезы, выведенные из источников

Этот документ связывает литературу с проверяемыми решениями. Он не содержит результатов текущего проекта.

| ID | Гипотеза | Основание | Что опровергает гипотезу |
|---|---|---|---|
| H01 | Shrinkage team rates к league prior лучше сырых последних средних для всех четырёх targets. | Dixon–Coles; `sport-prediction`; cold-start logic из `football-match-predictor` | нет устойчивого paired gain минимум в большинстве temporal folds |
| H02 | Attack/defence Poisson улучшит rolling baseline для голов и не ухудшит стабильность по лигам. | Dixon & Coles (1997); `penaltyblog` | MAE/deviance хуже baseline или gain держится на одной лиге |
| H03 | Poisson GBDT поверх компактных ratings/rolling features улучшит линейный Poisson. | Hubáček et al. (2019); Yeung et al. (2024); `tikaml` | gain нестабилен или runtime/complexity непропорциональны |
| H04 | Экспоненциальный time decay полезнее фиксированного длинного окна. | Dixon & Coles; Koopman & Lit | ни один decay не улучшает locked folds после учёта tuning |
| H05 | Раздельные home/away состояния полезнее общего team average. | home advantage в Dixon–Coles и Koopman–Lit; side findings `sport-prediction` | нет paired improvement для side MAE |
| H06 | Lagged profiles неизвестных event codes добавляют сигнал сверх результатов прошлых матчей. | Pappalardo et al.; `socceraction`; `atomic-spadl` | mapping нестабилен между сезонами/feeds или event ablation не улучшает folds |
| H07 | Нейтральные code-frequency features надёжнее ручного семантического mapping. | vendor heterogeneity в Pappalardo et al. и `socceraction` | доказанный stable mapping даёт лучший OOS gain без leakage |
| H08 | Для угловых negative binomial превосходит Poisson при устойчивой сверхдисперсии. | Yip et al. (2024); `sport-prediction` | variance-to-mean близко к 1 или NB не улучшает deviance/MAE |
| H09 | Frozen model с последовательным обновлением feature state лучше полностью замороженных на cutoff features. | dynamic states Koopman & Lit; правило работодателя | online state не улучшает folds или создаёт timing ambiguity |
| H10 | Bivariate dependence не оправдает сложность как основной метод expectations. | слабый OOS вклад covariance в Koopman & Lit | значимый повторяемый gain по target и total metrics при допустимом runtime |
| H11 | Исходная odds-гипотеза запрещена ТЗ; исключена без эксперимента. E010: только разрешённые внешние данные при доказанной availability. | оригинальный README_RU.md; литература остаётся историческим источником | нет допустимого timestamp/downloader/fallback или устойчивого gain |
| H12 | Ансамбль полезен только при разнокоррелированных fold-stable errors. | portfolio/ensemble отрицательные результаты Hubáček et al.; `tikaml` | нет устойчивого paired gain над лучшим компонентом |

Формальные эксперименты и порядок проверки зафиксированы в дорожных картах ([docs/roadmap_v2.md](../docs/roadmap_v2.md) и далее по циклам), результаты — в [experiments/experiment_log.csv](../experiments/experiment_log.csv) и [experiments/metrics_summary.md](../experiments/metrics_summary.md).

## Итоговые вердикты по гипотезам (реестр закрыт 20 декабря 2026)

| Гипотеза | Итог | Ключевые эксперименты |
|---|---|---|
| H01 — сглаживание rolling rates | Принята частично (вошло в базу) | E002, E012 |
| H02 — структура Poisson; совместная атака/защита | База принята; совместная модель отклонена | E003, E014R1 |
| H03 — Poisson-бустинг | Принята | E005 |
| H04/H05 — decay и venue states | Приняты частично | E004, E012 |
| H06 — событийные профили | Принята для feed-1 (вошла в лидера v5–v6) | E006, E019, V517, V610 |
| H07 — семантика кодов | Не подтверждена; нейтральные обозначения, допуск по устойчивости | R03, V610 |
| H08 — отрицательный бином для угловых | Отклонена | E007, E025 |
| H09 — последовательное обновление состояния | Принята | E008, E029C |
| H10 — зависимость / total-share | Отклонена | E024, R07, V609 |
| H11 — внешние данные | Заблокирована доступностью источников | E010, V334, V522, V611 |
| H12 — ансамбль | Принята (все лидеры v3–v6 — ансамбли) | R08–R11, V404–V417, V605 |
| H13 — рейтинги | Margin Elo принят; графовые рейтинги ниже порога | E013, R04 |
| H14 — истории статистики | Качество ударов принято; объединённые истории ниже порога | R06, E016R1, V606 |
| H15 — контекст матча | Отклонена | E017, E017B |
| H16 — адаптация популяции | Отклонена | E018 |
| H17 — пространственно-временные события | Отклонена | E020, E021 |
| H18 — фьюжн провайдеров | Отклонена | E022 |
| H19 — признаки угловых | Ниже порога | E023 |
| H20 — семейства моделей | Не сменили лидера | E026, R09, V516 |
| H21 — временной подбор гиперпараметров | Не подтверждён | E027, R10 |
| H22 — ансамбли и остаточные модели | Ансамбли приняты; остаточные отклонены | R11B, E028, V407 |
| H23 — среднее + медиана | Принята в R08, позже поглощена ансамблями | R08 |
