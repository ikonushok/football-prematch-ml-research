# The-2023-Soccer-Prediction-Challenge

## Назначение и состав

Репозиторий команды Friends of 3-1-0 для Soccer Prediction Challenge 2023. Содержит C# solution, входные/выходные Excel-файлы и CSV submission. Python-кода, unit tests и воспроизводимого environment lock нет.

## Реализованный метод

- Данные сезонов загружаются из FotMob API.
- Для каждой команды ведётся Elo с home bonus и multiplier по разнице голов.
- Средние home/away scored/conceded goals комбинируются с Elo difference.
- Линейная регрессия вручную решается через normal equation и самописное обращение матрицы.
- Два независимых Poisson распределения дают exact-score и 1X2 probabilities.
- Формируются отчёты RPS и RMSE в Excel.

## Критические методологические дефекты

1. `testSet = games.Skip(games.Count * 4 / 5)`, но `trainingSet = games.Take(games.Count / 4 * 5)`. При обычном размере сезона второе выражение больше `games.Count`, поэтому `Take` возвращает весь список, включая test matches.
2. `Team.gh/gch/ga/gca` вычисляются по `games`, а не по `trainingSet`. Даже при исправлении split командные средние содержали бы test outcomes.
3. В output tuple во время test loop используются `games[i]`, а не `testSet[i]`, что может рассинхронизировать identifiers и фактические outcomes.
4. Порядок матчей принимается как возвращённый API; явная сортировка по kickoff timestamp отсутствует.
5. Исключения местами подавляются пустыми `catch`, что маскирует пропуски и ошибки.
6. Normal equation без regularization и устойчивого linear algebra создаёт численный риск.

## Применимость

Использовать результаты и отчёты этого репозитория как evidence качества нельзя из-за target leakage. Полезны только общие идеи Elo + Poisson и форматирование probability grid. Код не следует переносить.

## Решение для проекта

Статус: **не использовать как baseline; сохранить как антипример leakage audit**.
