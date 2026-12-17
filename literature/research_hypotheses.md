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

Формальные эксперименты, метрики принятия и порядок проверки описаны в `experiments/hypotheses.md` и `experiments/experiment_log.csv`.

Статус после EDA: H01–H10/H12 — не проверены модельными экспериментами; описательные наблюдения см. docs/research_report.md. H11 в исходной формулировке запрещена.
