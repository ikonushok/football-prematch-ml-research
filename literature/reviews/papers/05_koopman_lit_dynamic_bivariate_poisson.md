# Koopman & Lit: dynamic bivariate Poisson

## Источник

Siem Jan Koopman, Rutger Lit. “A Dynamic Bivariate Poisson Model for Analysing and Forecasting Match Results in the English Premier League”. Позднее опубликовано в *JRSS Series A*, 178(1), 167–186. DOI: <https://doi.org/10.1111/rssa.12042>.

Локальная копия: `literature/papers/05_Koopman_Lit_Dynamic_Bivariate_Poisson.pdf`.

## Метод

- Пара голов моделируется bivariate Poisson с отдельными home/away intensities и общим covariance component.
- Attack и defence strengths каждой команды меняются во времени как latent state.
- Получается высокоразмерная non-Gaussian state-space model; для 36 команд state vector содержит 72 компоненты.
- Оценивание выполняется maximum likelihood и importance sampling; пропуски из-за повышения/вылета команд обрабатываются state-space framework.
- Данные EPL: сезоны 2003/04–2011/12; первые семь сезонов используются для оценки и диагностики, последние два — out-of-sample.

## Результаты, сообщённые авторами

- Полная динамическая спецификация имела наименьший out-of-sample squared loss среди рассмотренных вариантов: 2088.40.
- Удаление covariance parameter почти не ухудшало forecast loss на коротком OOS, хотя dependence был значим in-sample.
- Удаление home advantage или временной динамики существенно ухудшало fit и forecast loss.
- Авторы также показали положительную historical betting return, но этот вывод зависит от периода и стратегии.

## Значение для тестового задания

Работа обосновывает две гипотезы: team strengths должны быть time-varying, а home и away counts потенциально зависимы. Для тестового задания полный importance-sampling state-space fit слишком рискован по сложности и времени. Реалистичные приближения:

- exponentially weighted attack/defence rates;
- Elo/GAS-style online state;
- bivariate dependence как optional ablation, а не основной компонент;
- promoted/new teams через league prior и shrinkage.

## Ограничения переноса

- Исследование только по голам EPL; угловые и multi-league heterogeneity не проверялись.
- State-space fit сложен для notebook, который должен уложиться в 6 CPU-часов.
- Выигрыш covariance parameter в forecasting был слабее его in-sample significance — важное предупреждение против усложнения без OOS gain.
