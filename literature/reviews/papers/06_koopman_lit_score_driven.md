# Koopman & Lit (2019): score-driven time-series models

## Источник

Siem Jan Koopman, Rutger Lit. “Forecasting football match results in national league competitions using score-driven time series models”. *International Journal of Forecasting*, 35, 797–809. DOI: <https://doi.org/10.1016/j.ijforecast.2018.10.011>.

Локальная копия: `literature/papers/06_Koopman_Lit_Score_Driven_Models.pdf`.

## Метод

- Сравниваются три представления результата: пара голов (bivariate Poisson), разность голов (Skellam) и категория 1X2 (ordered probit).
- Time-varying strengths обновляются observation-driven уравнением `f[t+1] = omega + B f[t] + A s[t]`, где `s[t]` — scaled score predictive density.
- Рассматриваются static, semi-dynamic, dynamic и state-space variants.
- Данные: 17 сезонов шести европейских лиг. 1999–2009 — initial estimation, 2009–2016 — rolling out-of-sample forecasting.
- Почти 15 000 probability forecasts оцениваются по average RPS, Diebold–Mariano tests и betting simulation.
- Перед каждым новым туром static parameters переоцениваются на всех доступных данных — это отличается от правила работодателя, запрещающего переобучение модели в spring test.

## Результаты, сообщённые авторами

- Dynamic count models в целом улучшали static versions.
- Для England/Germany/Spain лучшие варианты имели ARPS примерно 0.199–0.209 против 0.198–0.217 у static models, в зависимости от лиги и спецификации.
- Score-driven estimates требовали менее 10 секунд на model fit, тогда как state-space counterpart — около часа; forecasting accuracy была сопоставима или лучше.
- В betting simulation dynamic Skellam был сильнее bivariate Poisson в крупных лигах, но финансовый критерий не совпадает с метриками задания.

## Значение для тестового задания

Score-driven update особенно релевантен правилу “признаки обновлять можно, модель переобучать нельзя”. Коэффициенты `omega/A/B` можно оценить до validation/test cutoff и заморозить, а latent team state обновлять последовательно после каждого сыгранного матча. Это точнее соответствует deployment simulation, чем повторный fit.

## Рекомендуемая упрощённая проверка

- замороженные коэффициенты;
- online team states отдельно для goals-for/goals-against и corners-for/corners-against;
- сортировка по kickoff timestamp;
- batch-safe обработка одновременно начинающихся матчей: предсказать весь timestamp batch, затем обновить state;
- сравнение с rolling/EWMA features по четырём target metrics.

## Ограничения

- Paper re-estimates static parameters по ходу OOS, что в исходном виде нарушит правило тестового задания.
- Основная метрика paper — 1X2 RPS, а не count deviance.
- Полная аналитика score functions для четырёх targets может быть неоправданна; сначала нужен простой online-state baseline.
