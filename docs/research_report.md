# Исследовательский отчёт: prematch goals and corners

## Резюме

Подготовлена методологическая база для решения тестового задания: четыре side-specific count expectations, строгая point-in-time обработка, frozen-model temporal validation и контролируемое усложнение от rolling baseline к Poisson boosting. Наиболее важный вывод — качество решения будет определяться корректностью временного контура не меньше, чем классом модели.

Исходный архив работодателя в проекте отсутствует, поэтому собственные модели не обучались и результаты не заявляются.

## Что выполнено

- текст задания сохранён отдельно от интерпретации;
- проверены 7 научных PDF, у 6 извлечён полный текст, один является сканом;
- созданы 7 индивидуальных обзоров статей;
- статически проанализированы 10 открытых репозиториев и созданы отдельные обзоры;
- сформированы consolidated literature review и method comparison;
- сформулированы 12 проверяемых гипотез с источниками и falsification criteria;
- подготовлены validation protocol, leakage audit, data dictionary и experiment registry;
- построен roadmap от schema audit до финального notebook.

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

1. Воспроизвести employer baseline E000.
2. Установить E001/E002 как sanity и сильный rolling baseline.
3. Проверить Poisson GLM, decay и venue states E003/E004.
4. Проверить Poisson GBDT E005.
5. Только затем — event features E006 и NB corners E007.
6. Sequential update E008 обязателен как отдельная ablation.
7. Ensemble/external sources допускаются только при доказанной пользе и операционной надёжности.

## Организация дальнейшей разработки

Переиспользуемый код разрабатывается в `src/`. Запускаемые эксперименты размещаются в `scripts/`, используют модули `src/` и фиксируют результаты в `experiments/`. Исследовательские notebooks не создаются.

В проекте останутся только два notebooks: исходный baseline `notebooks/take_home.ipynb` и создаваемый в самом конце `notebooks/final_solution.ipynb`. В финальный notebook войдёт только лучшее подтверждённое решение; он будет тонким слоем запуска и отчёта над кодом `src/`.

## Что пока невозможно проверить

- фактические колонки и dtypes пяти файлов;
- timezone и temporal coverage;
- пересечение core/open;
- coverage и ontology трёх feeds;
- исходный baseline, декабрьский split и метрики;
- runtime и memory финального notebook.

Причина одна: `README_RU.md`, `take_home.ipynb` и Parquet работодателя отсутствуют в проекте.

## Следующее обязательное действие

Добавить оригинальный архив без изменения файлов. Затем выполнить этап 2 roadmap: hashes, schema/notebook audit и уточнение data dictionary. Только после этого допустимо писать feature/model code и запускать зарегистрированные эксперименты.
