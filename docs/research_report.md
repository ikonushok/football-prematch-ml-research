# Исследовательский отчёт: prematch goals and corners

## Резюме

Подготовлена методологическая база для решения тестового задания: четыре side-specific count expectations, строгая point-in-time обработка, frozen-model temporal validation и контролируемое усложнение от rolling baseline к Poisson boosting. Наиболее важный вывод — качество решения будет определяться корректностью временного контура не меньше, чем классом модели.

Оригиналы получены; завершён EDA. E000 воспроизведён. На F1–F3 выполнены
E001–E009: E006 принят как event-profile ablation, E007 и E008 отклонены,
E009 принят как ансамбль E005/E006 с весом E006 `0.75`. После фиксации модели
E009 выполнен однократный December holdout; spring не читался. E010 остаётся
обязательной, но отложенной исследовательской веткой внешних данных.

## Что выполнено

- текст задания сохранён отдельно от интерпретации;
- проверены 7 научных PDF, у 6 извлечён полный текст, один является сканом;
- созданы 7 индивидуальных обзоров статей;
- статически проанализированы 10 открытых репозиториев и созданы отдельные обзоры;
- сформированы consolidated literature review и method comparison;
- сформулированы 12 проверяемых гипотез с источниками и falsification criteria;
- подготовлены validation protocol, leakage audit, data dictionary и experiment registry;
- построен roadmap от schema audit до финального notebook.
- зарегистрированы результаты E001–E009 и обновлена сводка метрик;
- зафиксирован E009 как лучший development-кандидат;
- выполнен locked December holdout E009 без последующего tuning.

## Ключевые исследовательские выводы

### 1. Сильный baseline должен быть динамическим, но простым

Shrunk rolling/EWMA for/against rates и attack/defence Poisson покрывают главные эффекты: сила команды, соперник, home advantage, recency и cold start. Они интерпретируемы, быстры и естественно обновляют state без refit.

### 2. Boosting — следующий шаг, а не отправная точка

Литература не подтверждает автоматическое преимущество сложных sequence/deep architectures. Poisson GBDT на компактном, проверенном feature set лучше соответствует CPU limit и official deviance.

### 3. Угловые требуют отдельной диагностики

Для угловых вероятна сверхдисперсия, поэтому NB имеет смысл как ablation. Но total-only corner model недостаточна: employer оценивает обе стороны и сумму, а open reference показывает, что signal для распределения между сторонами может быть сильнее, чем для total.

### 4. Event feeds полезны только как lagged history

Неизвестные codes не следует семантически угадывать. Безопасный путь — train-only profile/mapping, stability check и использование агрегатов прошлых матчей. Текущие события матча являются прямой утечкой.

### 5. Model freeze нужно реализовать архитектурно

Estimator/preprocessing отделяются от mutable feature state. В spring loop разрешён `state.update`, но запрещены `fit`, `partial_fit`, пересчёт imputation и ensemble weights. Матчи одинакового kickoff предсказываются одним batch до update.

### 6. Метрики чужих проектов не являются доказательством

Статический аудит выявил как хорошие pattern'ы (`shift(1)`, as-of joins, paired folds), так и серьёзные утечки (test в train, full-dataset preprocessing, future H2H). Поэтому код не переносится без собственного temporal audit.

## Рекомендуемый экспериментальный маршрут

1. Установить E001/E002 как sanity и сильный rolling baseline.
3. Проверить Poisson GLM, decay и venue states E003/E004.
4. Проверить Poisson GBDT E005.
5. Event features E006 дали небольшой устойчивый development gain; время
   публикации feed остаётся неподтверждённым.
6. NB corners E007 и frozen-state E008 отклонены по development metrics.
7. E009 ensemble принят с весом E006 `0.75`.
8. E010 — обязательная исследовательская ветка внешних данных; она должна быть
   выполнена после holdout, но не может нарушать запрет odds и network-free
   submission path.

## Организация дальнейшей разработки

Переиспользуемый код разрабатывается в `src/`. Запускаемые эксперименты размещаются в `scripts/`, используют модули `src/` и фиксируют результаты в `experiments/`. Исследовательские notebooks не создаются.

В проекте останутся только два notebooks: исходный baseline `notebooks/take_home.ipynb` и создаваемый в самом конце `notebooks/final_solution.ipynb`. В финальный notebook войдёт лучшее решение после E010 и holdout review; он будет тонким слоем запуска и отчёта над кодом `src/`.

## Фактические результаты EDA (17.12.2026)

Доказательства и хеши: [source_inventory.md](source_inventory.md). Структура и missingness: [data_dictionary.md](data_dictionary.md). Целевые распределения ниже — только core development до 01.12.2025.

| Target | Mean | Variance | Var/Mean |
|---|---:|---:|---:|
| home_goals_90 | 1,4798 | 1,6984 | 1,1478 |
| away_goals_90 | 1,1987 | 1,3750 | 1,1471 |
| home_corners_90 | 5,0922 | 8,2784 | 1,6257 |
| away_corners_90 | 4,3577 | 6,9630 | 1,5979 |

Суммарные голы: mean 2,6784, Var/Mean 1,0881; угловые: mean 9,4500, Var/Mean 1,2358. Разница home-away: 0,2811 гола, 0,7345 углового (разница маргинальных средних). Внутрилиговая сверхдисперсия угловых сохраняется. E007 подтвердил положительную dispersion, но Negative Binomial ухудшила development metrics и отклонена.

История (126 954 team-match development records, диагностический lag=0, строгий kickoff): медиана голов/угловых 59/42, менее 5 наблюдений 0,522%/3,413%; по venue 29/21 и 2,136%/9,138%. При lag=3ч без истории голов/угловых 0,061%/0,391%, xG/ударов 39,140%/24,844%. E001/E002/E004: отдельные counts, shrinkage, venue fallback. E005: xG/удары опциональны; покрытие open development 24,986%/34,056%.

| Feed | Матчи full | Коды | Dev core coverage | История >=1 при диагностическом лаге 24ч | После plausibility filter |
|---|---:|---:|---:|---:|---:|
| 1 | 130 369 | 177 | 99,943% | 98,020% | 97,939% |
| 2 | 56 696 | 65 | 30,121% | 32,478% | 32,435% |
| 3 | 16 586 | 156 | 4,432% | 19,144% | 13,621% |

E006: feed1 первым; coverage текущего матча не используется как feature.
Plausibility filter не доказывает время публикации. E008 показал ухудшение
frozen-state относительно sequential state. E010 — обязательная ветка только
для разрешённых внешних данных; bookmaker odds запрещены. H01–H10 проверены
зарегистрированными development-экспериментами, E010 ещё не выполнен.

## Следующий шаг

Выполнить E010: выбрать внешний источник, подтвердить его историческую
доступность, реализовать downloader с cached fallback и провести отдельную
temporal ablation. После этого закрыть E010 решением «включить» или «отклонить»
и собрать `notebooks/final_solution.ipynb`.
