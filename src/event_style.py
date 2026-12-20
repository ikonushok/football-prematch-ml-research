"""Feed1 descriptive histories without semantic interpretation."""
import numpy as np
from src.event_spatiotemporal import lagged_numeric


def style_history(d, matrix, phases):
    counts = np.column_stack([np.asarray(matrix[:, i::3].sum(axis=1)).ravel()
                              for i in range(3)]).astype(float)
    coverage = lagged_numeric(d, (counts.sum(axis=1) > 0)[:, None], ["feed1_coverage"])
    sided = counts[:, :2].sum(axis=1)
    shares = np.divide(counts[:, :2], sided[:, None], out=np.full_like(counts[:, :2], np.nan),
                       where=sided[:, None] > 0)
    # Separate venue histories by giving each team two distinct keys.
    venue = d.assign(home_team_id="H" + d.home_team_id.astype(str),
                     away_team_id="A" + d.away_team_id.astype(str))
    role = lagged_numeric(venue, shares, ["home_share", "away_share"])
    phase = phases.toarray().astype(float)
    phase[phase.sum(axis=1) == 0] = np.nan
    names = [f"feed1_bin{i}" for i in range(phase.shape[1])]
    pace = lagged_numeric(d, phase, names)
    league = d.assign(home_team_id="H" + d.league_id.astype(str),
                      away_team_id="A" + d.league_id.astype(str))
    norm = lagged_numeric(league, phase, names)
    return coverage, pace.join((pace - norm).add_suffix("_delta")).join(
        role[["home_home_share", "away_away_share"]])
