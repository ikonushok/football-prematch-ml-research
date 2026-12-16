# Roadmap выполнения тестового задания

Статусы отражают состояние на 16 декабря 2026 года. Исследовательская документация подготовлена до получения исходного архива; реализация и обучение не начинались.

## Этап 0. Доступ и фиксация постановки — выполнен

- подтверждена рабочая директория;
- сохранён точный текст задания;
- зафиксированы ограничения: point-in-time, spring model freeze, 6 CPU-часов, четыре outputs;
- подтверждён запрет на изменение оригиналов и использование Git.

**Gate:** `docs/test_assignment.md` и `docs/project_audit.md` согласованы.

## Этап 1. Источники и методология — выполнен

- проверены 7 PDF и подготовлены индивидуальные обзоры;
- статически проанализированы 10 репозиториев;
- подготовлены consolidated review, method matrix и hypotheses;
- сформированы validation protocol и leakage audit.

**Gate:** все заимствованные числа маркированы как reported, собственные результаты не выдуманы.

## Этап 2. Получение и неизменяемый аудит архива — заблокирован

Нужно добавить оригинальные `README_RU.md`, `take_home.ipynb` и пять Parquet-файлов.

После добавления:

1. зафиксировать пути, размеры и SHA-256;
2. прочитать оригинальные инструкции и notebook;
3. заполнить physical schema в `docs/data_dictionary.md`;
4. проверить relation core/open и coverage feeds;
5. не изменять оригинальные файлы.

**Gate:** schema audit завершён, temporal columns однозначны.

## Этап 3. Воспроизведение baseline — не начат

- разместить исходный baseline как `notebooks/take_home.ipynb`, не изменяя его содержательно;
- выполнить baseline сверху вниз в чистом окружении;
- зарегистрировать E000;
- проверить декабрьский split, official metrics и output contract;
- не исправлять baseline молча: каждое изменение — отдельный experiment ID;
- не создавать дополнительные исследовательские notebooks.

**Gate:** baseline воспроизводим, runtime и метрики записаны.

## Этап 4. Point-in-time feature layer — не начат

- реализовать переиспользуемые компоненты в `src/`, а не в notebook;
- canonical match table и deduplication;
- online state с equal-kickoff batching;
- rolling/EWMA features с `shift(1)`;
- league priors и cold-start;
- leakage unit tests L01–L18.

**Gate:** будущая строка не меняет прошлые features; model fit невозможен внутри evaluation loop.

## Этап 5. Baseline ladder — не начат

Последовательно E001–E005:

1. league mean;
2. shrunk rolling;
3. Poisson GLM;
4. time decay/venue ablations;
5. Poisson GBDT.

Эксперименты выполняются скриптами из `scripts/`, которые используют модули `src/`. Метрики и артефакты записываются в `experiments/`; notebook для каждого эксперимента не создаётся.

**Gate:** лучшая модель выбрана по нескольким development folds до locked holdout.

## Этап 6. Event research — не начат

- profile coverage трёх feeds;
- train-only vocabulary/mapping;
- lagged code-frequency features;
- stability analysis по season/feed;
- E006 ablation.

**Gate:** event features дают устойчивый gain и не используют same-match events. Иначе branch удаляется из final pipeline.

## Этап 7. Distribution/ensemble ablations — не начат

- E007 negative binomial corners после dispersion audit;
- E008 sequential state update;
- E009 ensemble только для complementary errors;
- optional E010 external snapshots только при воспроизводимом source contract.

**Gate:** complexity оплачена измеримым fold-stable improvement.

## Этап 8. Финальный notebook и отчёт — не начат

- выбрать лучший зарегистрированный experiment после всех обязательных ablations;
- создать второй и последний notebook `notebooks/final_solution.ipynb`;
- оставить в нём orchestration, краткий отчёт и вызовы готовых модулей `src/`, без дублирования исследовательского кода;
- обеспечить выполнение сверху вниз без ручных правок;
- фиксированный seed и минимальный `requirements.txt`;
- без сети для обязательного пути;
- `predictions_spring.parquet` в последней ячейке;
- short report: сделано, сработало, не сработало и почему;
- clean-environment execution с двукратным runtime reserve.

**Gate:** output IDs/schema точны, no refit audit пройден, notebook выполняется менее чем за 6 часов.

На момент сдачи в проекте должно быть ровно два `.ipynb`: baseline `take_home.ipynb` и `final_solution.ipynb`.

## Приоритет на семь дней после получения данных

| День | Приоритет | Решение к концу дня |
|---:|---|---|
| 1 | schema/notebook audit, E000 | понятны данные и baseline |
| 2 | online feature state, E001–E002 | есть leakage-safe сильный baseline |
| 3 | E003–E004 | выбран статистический count model |
| 4 | E005 | понятна ценность boosting |
| 5 | E006/E007 только если core стабилен | event/NB branches принимаются или отклоняются |
| 6 | locked holdout, ablations, runtime | модель и features заморожены |
| 7 | clean run, report, packaging | готов submission |

Если этап 4 не закрыт, event/deep/external ветки откладываются: корректность важнее сложности.
