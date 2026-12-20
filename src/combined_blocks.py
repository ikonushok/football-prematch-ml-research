"""R02 feature groups aligned by match ID."""
from src.team_statistics import build_team_statistics
from src.team_score_state import build_score_states
from src.match_context import build_match_context
from src.context_strength import build_context_strength
from src.availability import attach_fixed_result_availability


def blocks(matches, base, stats, dynamic):
    result = {"B": base}
    result["D"], _ = build_score_states(matches, base, **dynamic)
    season = build_match_context(matches)["season"]
    strength = build_context_strength(matches, season)
    result["C"] = season.join(strength["rank"]).join(strength["opposition"])
    for suffix in ("", "24"):
        history = matches if not suffix else attach_fixed_result_availability(
            matches.drop(columns="availability_time"), delay_hours=24)
        values, coverage = build_team_statistics(history, stats["fields"],
            **{k:stats[k] for k in ("half_life_days","team_shrinkage","league_shrinkage")})
        result["S"+suffix], result["P"+suffix] = values, coverage
    for x in result.values():
        if not x.index.is_unique or not x.index.sort_values().equals(base.index.sort_values()):
            raise ValueError("Inconsistent feature IDs")
    return result


def design(groups, name):
    suffix = "24" if name.endswith("24") else ""
    extra = [groups[c+suffix if c in "PS" else c] for c in name.removesuffix("24")[1:]]
    return groups["B"].join(extra) if extra else groups["B"]
