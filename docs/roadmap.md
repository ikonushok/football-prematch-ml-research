# Roadmap выполнения тестового задания

Статусы на 17 декабря 2026 года: исходные данные получены, EDA завершён,
E000 воспроизведён, E001–E009 выполнены, E009 зафиксирован как лучший
development-кандидат, а December holdout E009 проверен однократно. E010 —
обязательная исследовательская ветка, отложенная до текущего этапа упаковки
из-за отсутствия подтверждённого внешнего source contract.

## Этап 0. Доступ и фиксация постановки — выполнен

- подтверждена рабочая директория;
- сохранён точный текст задания;
- зафиксированы ограничения: point-in-time, spring model freeze, 6 часов wall time, четыре outputs;
- подтверждён запрет на изменение оригиналов и использование Git.

**Gate:** `docs/test_assignment.md` и `docs/project_audit.md` согласованы.

## Этап 1. Источники и методология — выполнен

- проверены 7 PDF и подготовлены индивидуальные обзоры;
- статически проанализированы 10 репозиториев;
- подготовлены consolidated review, method matrix и hypotheses;
- сформированы validation protocol и leakage audit.

**Gate:** все заимствованные числа маркированы как reported, собственные результаты не выдуманы.

## Этап 2. Получение и неизменяемый аудит архива — EDA выполнен

- все семь файлов размещены, повторно подтверждены хеши, схемы и связи;
- выполнен полный потоковый EDA; доказательства: [source_inventory.md](source_inventory.md), результаты: [research_report.md](research_report.md);
- синхронизация документов подготовлена, проверить применение локально.

**Gate:** диагностическая часть PASS; подтверждённое время публикации результатов/событий отсутствует (HOLD). Для E000 допустимо воспроизведение оригинала как исторической контрольной точки, не как leakage-safe модели. Для этапа 4 нужна утверждённая availability policy и тесты.

## Этап 3. Воспроизведение baseline — выполнен

- `notebooks/take_home.ipynb` воспроизведён без изменений в отдельном Python-процессе;
- E000 зарегистрирован: 2 211 декабрьских predictions, runtime 2,506 с, peak RSS 2 032 205 824 bytes;
- оригинальные восемь и унифицированные десять метрик сформированы; E000 остаётся исторической baseline-контрольной точкой;
- spring не читался и output contract для spring не тестировался;
- timing risk оригинального `shift(1)` остаётся HOLD; E000 — историческая контрольная точка, не leakage-safe reference.
- После фиксации E009 выполнен отдельный December holdout; его артефакты находятся
  в `experiments/results/E009/holdout_private/` и не использовались для tuning.

**Gate:** пройден для воспроизведения baseline: runtime и метрики записаны, оригинальные метрики и дополнительные две суммы/единый deviance разделены, holdout не используется для tuning.

## Этап 4. Point-in-time feature layer — в работе

- реализовать переиспользуемые компоненты в `src/`, а не в notebook;
- canonical match table и deduplication;
- online state с equal-kickoff batching;
- rolling/EWMA features с явным availability gate (одного `shift(1)` недостаточно);
- league priors и cold-start;
- leakage unit tests L01–L18.

Первый кодовый срез реализован: canonical table использует `open_matches` как
единственный источник строк и targets; `FeatureState` строит team-history
features batch-before-update; `configs/availability_policy.json` фиксирует
основной сценарий `kickoff + 3h` и sensitivity scenario `kickoff + 24h`.
Оба являются явно заявленными допущениями, а не подтверждённым временем
публикации результата; temporal verdict для реальных данных остаётся HOLD.
Синтетические unit tests покрывают релевантные инварианты current-target,
future availability, row-order и equal-kickoff.

**Gate:** будущая строка не меняет прошлые features; model fit невозможен внутри evaluation loop.

## Этап 5. Baseline ladder — завершён

Последовательно выполнены E001–E005:

1. league mean;
2. shrunk rolling;
3. Poisson GLM;
4. time decay/venue ablations;
5. Poisson GBDT.

E001 выполнен на F1–F3 как point-in-time league-prior baseline с основным
сценарием доступности `kickoff + 3h`. Полные fold-level и macro metrics,
маски, runtime и artifact зарегистрированы в `experiments/experiment_log.csv`
и `experiments/results/E001/metrics.json`. December и spring не читались.
Это контрольная точка для E002–E005, а не финальный выбор модели; sensitivity
scenario `kickoff + 24h` ещё не выполнен.

E002 выполнен как shrunk expanding team for/against baseline. Выбран `k=10`
из заранее заданной сетки; кандидат прошёл правило сравнения с E001 на всех
трёх development folds. Числа, fold masks и runtime — в experiment registry
и `experiments/results/E002/metrics.json`; это не результат locked holdout.

E002S24 повторил зарегистрированный E002 с `kickoff + 24h`, без tuning и без
чтения December/spring. Изменение каждой из десяти macro metrics относительно
основного сценария `kickoff + 3h` не превысило 0,012%; это sensitivity evidence,
но не доказательство фактической availability источника.

E003 выполнен как fold-local Poisson GLM. Выбран `alpha=0.1` из фиксированной
сетки; кандидат прошёл правило сравнения с E002 на всех трёх folds. Полные
evidence находятся в `experiments/results/E003/metrics.json`; December и
spring не читались.

Эксперименты выполняются скриптами из `scripts/`, которые используют модули `src/`. Метрики и артефакты записываются в `experiments/`; notebook для каждого эксперимента не создаётся.

E004 выбрал `venue_decay_90`, E005 — `shallow_15` Poisson GBDT. Все результаты
зарегистрированы в `experiments/metrics_summary.md` и `experiment_log.csv`.

**Gate:** пройден; лучшая основа выбрана по development folds до locked holdout.

## Этап 6. Event research — завершён

- profile coverage трёх feeds;
- train-only vocabulary/mapping;
- lagged code-frequency features;
- stability analysis по season/feed;
- E006 выполнен: feed1 lagged neutral-code profiles, top-20 codes, train-only
  vocabulary. Кандидат принят относительно E005 с общим score 0.9993.
- Временная доступность event feed не подтверждена источником; результат имеет
  статус scenario evidence с условием `event_time < kickoff + 3h`.

**Gate:** пройден для исследовательского кандидата; same-match events не
используются. Перед финальной упаковкой сохраняется риск неподтверждённой
publication availability.

## Этап 7. Distribution/ensemble ablations — завершён

- E007 negative binomial corners после dispersion audit;
- E008 sequential state update;
- E009 ensemble только для complementary errors;
- E009 ensemble выполнен: вес E006 `0.75`, кандидат принят относительно E005.
- E010 — обязательная внешняя исследовательская ветка; её запуск отложен до
  подготовки source timestamp/downloader/fallback contract.

**Gate:** E007 и E008 отклонены; E009 принят с небольшим улучшением во всех
трёх folds. Для текущего кандидата gate пройден.

## Этап 8. Финальный notebook и отчёт — в работе после E010

- выбрать лучший зарегистрированный experiment после E010 и locked holdout;
- создать второй и последний notebook `notebooks/final_solution.ipynb`;
- оставить в нём orchestration, краткий отчёт и вызовы готовых модулей `src/`, без дублирования исследовательского кода;
- обеспечить выполнение сверху вниз без ручных правок;
- фиксированный seed и минимальный `requirements.txt`;
- без сети для обязательного пути;
- `predictions_spring.parquet` в последней ячейке;
- short report: сделано, сработало, не сработало и почему;
- clean-environment execution с двукратным runtime reserve.

**Gate:** output IDs/schema точны, no refit audit пройден, notebook выполняется менее чем за 6 часов.

## Этап 9. E010 external-data research — отложен, обязателен

- определить разрешённый внешний источник без bookmaker odds;
- подтвердить историческое время публикации и доступность до kickoff;
- реализовать воспроизводимый downloader с локальным cached fallback;
- провести train-only availability audit и F1–F3 ablation;
- сравнить E010 с E009 без повторного tuning на December holdout.

**Gate:** внешний источник либо даёт устойчивый improvement и проходит temporal
audit, либо документируется как исследованный и отклонённый. В любом случае
E010 должен быть выполнен как обязательная исследовательская ветка; mandatory
network в final notebook не допускается.

На момент сдачи в проекте должно быть ровно два `.ipynb`: baseline `take_home.ipynb` и `final_solution.ipynb`.

## Приоритет на семь дней после получения данных

| День | Приоритет | Решение к концу дня |
|---:|---|---|
| 1 | schema/notebook audit, E000 | понятны данные и baseline |
| 2 | online feature state, E001–E002 | есть leakage-safe сильный baseline |
| 3 | E003–E004 | выбран статистический count model |
| 4 | E005 | понятна ценность boosting |
| 5 | E006–E009 | event, NB, state и ensemble branches проверены |
| 6 | E010 external-data research | обязательная ветка исследована и закрыта |
| 7 | final notebook, clean run, report | готов submission |

Если E010 не проходит source contract, внешний компонент не включается в
mandatory submission path, но ветка всё равно должна быть исследована и
документирована.
