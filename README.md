# football-prematch-ml-research
Reproducible pre-match football forecasting with point-in-time feature engineering, multi-source event analysis, temporal validation and probabilistic count modeling.

## Текущий статус

E028 завершён. Взвешенный ансамбль улучшил E013 до score 0,998414 и не достиг порога отбора. Следующий этап E010 — обязательное исследование внешних данных. Доступность результатов остаётся HOLD. [Выводы](docs/research_report.md) · [Сводка](experiments/metrics_summary.md).

## Навигация

Все пункты ниже — интерактивные ссылки на файлы проекта.

### Задание и управление проектом

- [Исходное тестовое задание](docs/test_assignment.md)
- [Аудит проекта](docs/project_audit.md)
- [Организация кода, `notebooks/`, `src/` и `scripts/`](docs/code_organization.md)
- [План работ до submission](docs/roadmap.md)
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

Индивидуальные обзоры доступны в каталогах [статей](literature/reviews/papers/) и [репозиториев](literature/reviews/repositories/).
