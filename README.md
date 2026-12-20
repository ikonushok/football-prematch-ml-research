# football-prematch-ml-research
Reproducible pre-match football forecasting with point-in-time feature engineering, multi-source event analysis, temporal validation and probabilistic count modeling.

## Текущий статус

Roadmap v2 завершена. [Roadmap v3](docs/roadmap_v3.md) закрыта по V336 с двумя ограничениями. [Лидер v3 V321.joint](docs/research_report.md) выиграл 0,0582% к R11C на F1–F3. Внешний календарь не подтверждён, независимой оценки нет. Ноутбук v2 использует R11C, резерв E013. [Краткий отчёт](docs/solution_report_v2.md) · [Таблица экспериментов](experiments/metrics_summary.md) · [Аудит источников](docs/external_sources_e010.md).

[Roadmap v4](docs/roadmap_v4.md) прошла повторный аудит. Лидер разработки — V508W.fixed01. Его выигрыш к V509.blend10 — 0,000124% на F1–F3, интервал включает отсутствие выигрыша. V509 и V417S1 сохранены как близкие варианты. V520 исключён из допуска до подтверждения доступности использованной статистики. V408–V414 частичны, V415–V417 требуют повторного выполнения, V418 заблокирован. [Аудит и план v5](docs/roadmap_v5.md).

## Запуск v2

Установить зависимости из [requirements.txt](requirements.txt) в окружение Python 3.11. Для проверки нужны исторические файлы в `data/` и весенние файлы того же формата в `data/spring/`. Запустить ячейки финального ноутбука по порядку из корня проекта или каталога `notebooks/`. В последней ячейке записывается `predictions_spring.parquet` в корень проекта. Сетевые подключения и каталог экспериментов для прогноза не нужны. Доступность результатов через три часа остаётся модельным допущением.

- [take_home.ipynb](notebooks/take_home.ipynb) — неизменённый исходный пример.
- [data_audit_v2.ipynb](notebooks/data_audit_v2.ipynb) — аудит данных.
- [final_solution_v2.ipynb](notebooks/final_solution_v2.ipynb) — зафиксированное решение R11C.

Для технической проверки без весенних данных предусмотрен `python scripts/verify_notebook_v2.py`. Он использует временную папку и синтетические матчи. Итоговые прогнозы работодателя при этом не создаются.

## Навигация

Все пункты ниже — интерактивные ссылки на файлы проекта.

### Задание и управление проектом

- [Исходное тестовое задание](docs/test_assignment.md)
- [Аудит проекта](docs/project_audit.md)
- [Организация кода, `notebooks/`, `src/` и `scripts/`](docs/code_organization.md)
- [Дорожная карта v2](docs/roadmap_v2.md) · [Предыдущая версия](docs/roadmap.md)
- [Итоговый исследовательский отчёт](docs/research_report.md)

### Методология и контроль качества

- [Методология prematch-модели](docs/methodology.md)
- [Сравнительная матрица методов](docs/method_comparison.md)
- [Протокол временной валидации](docs/validation_protocol.md)
- [Leakage audit](docs/leakage_audit.md)
- [Словарь данных](docs/data_dictionary.md)
- [Реестр источников](docs/source_inventory.md)
- [Проверка согласованности документации](docs/documentation_consistency_check.md)

### Литература и эксперименты

- [Консолидированный обзор литературы и репозиториев](literature/literature_review.md)
- [Исследовательские гипотезы](literature/research_hypotheses.md)
- [План проверки экспериментов](experiments/hypotheses.md)
- [Реестр экспериментов и метрик](experiments/experiment_log.csv)
- [Краткая таблица метрик экспериментов](experiments/metrics_summary.md)

### Денежная оценка решения (исследовательская)

- [Football Quant Research](football_quant_research/README.md) — изолированный симулятор предматчевых ставок: читает только готовые прогнозы основного проекта, рыночные данные и результаты не входят в git и никуда не импортируются. Назначение — оценить, конвертируется ли выигрыш лидера в деньги против рынка.
- Итог (closing-прокси B365C, тоталы 2,5, 678 матчей F1–F3, 20.12.2026): лидер V605:fixed_blend против бейзлайна E011:E001 сокращает убыток в 3–5 раз и удерживает преимущество на нетронутом фолде F3 (−2,57 против −13,61 ед., +8,1 на 97 парных матчах), но в плюс против линии закрытия не выходит ни одна из моделей. Котировки в основном проекте по-прежнему запрещены; результаты не используются для отбора модели.

Индивидуальные обзоры доступны в каталогах [статей](literature/reviews/papers/) и [репозиториев](literature/reviews/repositories/).
