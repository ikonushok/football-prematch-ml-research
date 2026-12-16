# Dixon & Coles (1997): динамический Poisson и low-score correction

## Источник

Mark J. Dixon, Stuart G. Coles. “Modelling Association Football Scores and Inefficiencies in the Football Betting Market”. *Journal of the Royal Statistical Society: Series C*, 46(2), 265–280. DOI: <https://doi.org/10.1111/1467-9876.00065>.

Локальная копия: `literature/papers/04_Dixon_Coles_1997_Football_Scores.pdf`.

## Метод

- Голы хозяев и гостей имеют Poisson intensities, определяемые attack strength хозяев, defence strength соперника и home advantage.
- Для ячеек 0–0, 1–0, 0–1 и 1–1 вводится multiplicative correction `tau`, управляемая параметром `rho`; остальные score cells остаются произведением независимых Poisson marginals.
- Более старые матчи получают экспоненциально уменьшающийся вес `exp(-xi * age)`.
- `xi` выбирается по one-step-ahead predictive likelihood исходов, а не по in-sample likelihood.
- Модель оценивалась на английских лигах и кубках: 1992–1995 для построения, odds сезона 1995–1996 для внешней betting evaluation.

## Результаты и смысл

- Авторы показали систематическое отклонение low-score cells от независимого Poisson.
- Выбранный decay `xi=0.0065` в единицах half-weeks соответствует примерно годовому half-life.
- Динамические attack/defence estimates и low-score correction улучшали реалистичность score probabilities.
- Исторически сообщённая положительная betting return относится к одному рынку и периоду; она не является доказательством современной доходности.

## Значение для тестового задания

Dixon–Coles — сильный интерпретируемый baseline для `home_goals` и `away_goals`. Однако работодатель оценивает ожидания и Poisson deviance каждого счётчика, поэтому low-score correction может почти не менять сами `lambda_home/lambda_away`. Практический план:

- сравнить independent Poisson attack/defence, time-decayed Poisson и boosting-Poisson;
- использовать decay только если он улучшает несколько frozen temporal folds;
- не переносить `rho` на угловые без отдельного обоснования;
- ограничить все state updates матчами со `start_time < prediction_time`.

## Ограничения

- Небольшой старый английский sample и букмекерский критерий отличаются от текущего multi-league задания.
- Модель предполагает простую параметрическую динамику; event-derived form может не помещаться в эту форму.
- Локальная PDF-копия сканированная, поэтому содержание было сопоставлено с publisher record и доступными полнотекстовыми копиями.
