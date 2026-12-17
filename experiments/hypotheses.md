# Реестр проверяемых гипотез

## Правила

- Каждая гипотеза проверяется на одинаковых frozen temporal folds.
- Новый вариант сравнивается с заранее указанным baseline на тех же матчах.
- Все preprocessing parameters оцениваются только на training data fold.
- Весенний период 01.03–31.05.2026 никогда не используется для выбора модели.
- Пустые метрики в `experiment_log.csv` означают «не запускалось», а не нулевой результат.

- Декабрь 2025 — locked holdout; не используется для tuning, выбора признаков и моделей.

## Гипотезы и тесты

### H01 — shrinkage rolling baseline

**Изменение:** team for/against rates со сглаживанием к league-season prior против league mean и несглаженных rolling means.

**Проверка:** E001–E002; grid по `k` и нескольким заранее заданным EWMA half-lives только внутри development folds.

**Принятие:** улучшение primary target metrics в большинстве folds, отсутствие тяжёлой деградации cold-start групп.

### H02/H04/H05 — Poisson structure, decay и venue states

**Изменение:** attack/defence Poisson, затем decay и раздельные home/away states.

**Проверка:** E003–E004 с ablations `no_decay`, `no_venue_split`, `no_league_context`.

**Принятие:** повторяемый paired gain по goal targets; для corner targets решение принимается отдельно.

### H03 — Poisson boosting

**Изменение:** нелинейная count model на том же безопасном feature set.

**Проверка:** E005 против лучшего E002–E004; фиксированный небольшой search space; CPU runtime фиксируется.

**Принятие:** gain устойчив на development folds и не зависит от одной лиги/сезона. Locked December holdout используется только после фиксации модели.

### H06/H07 — event-derived profiles

**Изменение:** lagged counts/rates неизвестных codes и, отдельно, устойчивые группы codes.

**Проверка:** E006. Mapping, vocabulary и rare-code threshold обучаются только на train каждого fold. Сравниваются feeds по coverage и stability.

**Принятие:** улучшение сверх score-only model при стабильном mapping и отсутствии same-match events.

### H08 — negative binomial corners

**Изменение:** NB/dispersion model вместо Poisson для home/away corners.

**Проверка:** E007 после train-only dispersion diagnostics.

**Принятие:** улучшение corner deviance и/или MAE, без численной нестабильности и с допустимым runtime.

### H09 — sequential state updates

**Изменение:** обновлять rolling/rating states после уже завершённых validation matches при frozen coefficients.

**Проверка:** E008 против states, зафиксированных на cutoff.

**Принятие:** consistent gain; audit подтверждает отсутствие `.fit` и корректный batch одинаковых kickoff.

### H10/H12 — dependence и ансамбль

**Изменение:** bivariate/derived dependence и weighted blend лучших независимых моделей.

**Проверка:** только после E001–E008. Вес подбирается на development folds и блокируется до locked holdout.

**Принятие:** ensemble улучшает лучшую одиночную модель, а не только среднее слабых вариантов; runtime остаётся безопасным.

### H11 — внешние данные

**Изменение:** Point-in-time lineup snapshots или другие разрешённые внешние признаки. Букмекерские коэффициенты запрещены в любом виде.

**Проверка:** обязательная исследовательская ветка после E009 и locked
holdout. Нужны downloader, timestamp audit и cached fallback. Основной
submission по-прежнему должен выполняться без обязательной внешней сети.

**Принятие:** измеримый gain плюс доказанная доступность будущих значений.
