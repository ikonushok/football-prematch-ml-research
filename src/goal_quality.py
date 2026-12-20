"""Released-match shot quality and opponent-normalized xG histories."""
from src.team_statistics import build_team_statistics


def goal_blocks(matches, stats):
    x = matches.set_index("match_id")
    prior = stats.loc[x.index]
    for side, other in (("home", "away"), ("away", "home")):
        s = side[0]
        shots = x["shots_"+s]
        x["quality_"+s] = x["xg_"+s] / shots.where(shots > 0)
        x["conversion_"+s] = (x[side+"_goals_90"] + 1) / (shots + 10)
        x["creation_"+s] = x["xg_"+s] / prior[f"stat_xg_{other}_against"].clip(lower=.25)
        x["allowed_"+s] = x["xg_"+other[0]] / prior[f"stat_xg_{other}_for"].clip(lower=.25)
    values, _ = build_team_statistics(x.reset_index(), ["quality", "conversion", "creation", "allowed"])
    return values.filter(regex="^stat_(quality|conversion)_"), values.filter(regex="^stat_(creation|allowed)_.*_for$")
