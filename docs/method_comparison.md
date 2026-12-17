# Сравнительная матрица методов

Оценки применимости являются методологическим выводом для данного задания, а не результатом запуска на данных работодателя.

| Метод | Голы | Угловые | Online state без refit | CPU/6 часов | Интерпретируемость | Основной риск | Приоритет |
|---|---|---|---|---|---|---|---|
| Global/league mean | базовый | базовый | да | отличный | высокая | не учитывает команды/форму | обязательный sanity baseline |
| Shrunk rolling for/against | высокий | высокий | да | отличный | высокая | выбор окна/decay | обязательный baseline |
| Attack/defence Poisson GLM | очень высокий | средний–высокий | да, при frozen coefficients | отличный | высокая | underdispersion/overdispersion, новые команды | основной статистический baseline |
| Dixon–Coles correction | высокий для score probabilities | низкий | да | хороший | высокая | почти не меняет marginal expectations | optional для голов |
| Time-decayed Poisson | высокий | высокий | да | хороший | высокая | decay может переобучиться | приоритетная ablation |
| Negative binomial | средний | высокий при сверхдисперсии | да | хороший | средняя | нестабильный dispersion estimate | corners branch после диагностики |
| Bivariate Poisson | средний | низкий–средний | сложно | средний | средняя | сложность при слабом OOS gain covariance | низкий приоритет |
| GAS/score-driven state | высокий | потенциально высокий | да | хороший | средняя | сложнее отладки и cold start | research branch |
| Poisson GBDT | высокий | высокий | признаки обновляются, model frozen | хороший | средняя | hidden leakage в features/preprocessing | основной ML-кандидат |
| Standard GBDT + clip | средний | средний | да | хороший | средняя | loss не согласован с count/deviance | только ablation |
| Deep sequence model | неопределённый | неопределённый | возможно | слабый без GPU | низкая | runtime и отсутствие стабильного gain | не включать без сильных доказательств |
| Market odds features | — | — | — | — | — | запрещены оригинальным ТЗ | исключить из E010 и всех остальных веток |
| Lagged event-code profiles | потенциально высокий | потенциально высокий | да | средний | средняя/низкая | неверная семантика и coverage shift | после безопасного baseline |
| Full SPADL/VAEP/xT | потенциально высокий | неизвестный | да после агрегации | средний–слабый | средняя | избыточная реализация и vendor mismatch | только при доказанном gain |
| Weighted ensemble | зависит от компонентов | зависит от компонентов | да | средний | низкая | усреднение коррелированных ошибок | финальная стадия |

## Матрица относительно критериев работодателя

| Требование | Предпочтительное решение | Причина |
|---|---|---|
| Четыре неотрицательных expectations | четыре count-compatible predictors | прямо соответствует output contract |
| MAE каждого target | оптимизировать/сравнивать по стороне | total-only модель может скрыть неверное распределение между командами |
| MAE суммы | считать сумму двух side predictions | согласует side и total outputs без отдельной несогласованной модели |
| Poisson deviance | Poisson objective или calibrated positive mean | loss требует положительного условного ожидания |
| Model freeze весной | fitted model + mutable deterministic state | отделяет обучение от разрешённого обновления истории |
| 6 часов CPU | компактные rolling features + GLM/GBDT | контролируемые runtime и память |
| Неизвестные event codes | нейтральные lagged aggregates, mapping только на train | исключает семантическую выдумку и test-label leakage |
| Воспроизводимость | минимум зависимостей, без mandatory external API | снижает риск исполнения у работодателя |

## Итоговый shortlist

1. Shrunk rolling/EWMA baseline.
2. Attack/defence Poisson с decay как интерпретируемая опора.
3. Poisson GBDT на компактных point-in-time features как основной кандидат.
4. Lagged event profiles и negative binomial corners как независимые ablations.
5. Ансамбль только после устойчивого выигрыша, зафиксированного в реестре экспериментов.

## Приоритет после EDA

E001–E005 — ядро; E006 начинается с feed1, E007 проверяет NB для угловых,
E008 проверяет online state, E009 проверяет ансамбль. E010 — обязательная
исследовательская ветка внешних данных после locked holdout; букмекерские
коэффициенты в неё не входят. См. [research_report.md](research_report.md).
