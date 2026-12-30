"""Step 3. Play context + opponent pass-protection quality for every rush.

Opponent protection (offense x season):
  opp_pfr      share of the offense's dropbacks on which the QB was pressured (Pro Football Reference
               advanced passing via nflverse, all dropbacks, all defenders). PRIMARY measure: it covers
               every snap, not just the snaps of tracked prospects.
  opp_track    pressure rate allowed to every TRACKED rusher in the competition data, leaving out the
               rushes of the player being measured (robustness check that needs no outside data).
  opp_tier     within-season thirds of opp_pfr: 'Strong' (fewest pressures allowed) / 'Average' / 'Weak'.
Output: outputs/tables/rushes.parquet  (= rush_plays + context, one row per rush)
"""
import os, urllib.request, numpy as np, pandas as pd
from common import RAW_DIR, TAB, EXT, rank_groups

PFR_URL = "https://github.com/nflverse/nflverse-data/releases/download/pfr_advstats/advstats_season_pass.csv"


def pfr_team_pressure():
    f = f"{EXT}/advstats_season_pass.csv"
    if not os.path.exists(f):
        urllib.request.urlretrieve(PFR_URL, f)
    a = pd.read_csv(f)
    a = a[a.season.isin([2023, 2024, 2025]) & (a.team != "2TM")].copy()
    a["team"] = a.team.replace({"LVR": "LV", "OAK": "LV", "LAR": "LA"})
    t = a.groupby(["team", "season"]).agg(att=("pass_attempts", "sum"), prs=("times_pressured", "sum")).reset_index()
    t["opp_pfr"] = t.prs / t.att
    return t.rename(columns={"team": "offense"})[["offense", "season", "opp_pfr"]]


if __name__ == "__main__":
    d = pd.read_parquet(f"{TAB}/rush_plays.parquet")
    pp = pd.read_csv(f"{RAW_DIR}/player_play.csv", low_memory=False,
                     usecols=["game_id", "play_id", "nfl_id", "possession_team", "blitzing", "pass_result", "time_to_pressure",
                              "pre_snap_home_score", "pre_snap_visitor_score", "team_abbr"])
    g = pd.read_csv(f"{RAW_DIR}/games.csv")
    pp = pp.merge(g[["game_id", "season", "season_type", "home_team_abbr"]], on="game_id")
    allr = pp[(pp.season_type == "REG") & (pp.blitzing == True) & pp.pass_result.notna()].copy()
    allr["offense"] = allr.possession_team.replace({"LAR": "LA"})
    allr["pr"] = allr.time_to_pressure.notna().astype(int)

    # leave-this-player-out pressure rate allowed by the offense (tracked rushers only)
    tot = allr.groupby(["offense", "season"]).pr.agg(["sum", "count"])
    own = allr.groupby(["offense", "season", "nfl_id"]).pr.agg(["sum", "count"])
    loo = own.join(tot, rsuffix="_t")
    loo["opp_track"] = (loo.sum_t - loo["sum"]) / (loo.count_t - loo["count"])
    d = d.merge(loo["opp_track"].reset_index(), on=["offense", "season", "nfl_id"], how="left")
    d = d.merge(pfr_team_pressure(), on=["offense", "season"], how="left")

    # tiers within season (each season's offenses split into thirds)
    tm = d[["offense", "season", "opp_pfr"]].drop_duplicates()
    tm["opp_tier"] = tm.groupby("season").opp_pfr.transform(lambda s: rank_groups(s, 3, labels=["Strong", "Average", "Weak"]))
    d = d.merge(tm[["offense", "season", "opp_tier"]], on=["offense", "season"], how="left")

    # simple context
    sc = pp.drop_duplicates(["game_id", "play_id"])[["game_id", "play_id", "possession_team", "home_team_abbr",
                                                      "pre_snap_home_score", "pre_snap_visitor_score"]]
    d = d.merge(sc, on=["game_id", "play_id"], how="left")
    home = d.possession_team == d.home_team_abbr
    d["score_diff_off"] = np.where(home, d.pre_snap_home_score - d.pre_snap_visitor_score,
                                   d.pre_snap_visitor_score - d.pre_snap_home_score).clip(-17, 17)
    d["shotgun"] = d.offense_formation.isin(["SHOTGUN", "EMPTY", "PISTOL"]).astype(int)
    d["ytg"] = d.yards_to_go.clip(upper=15)
    d["late_pressure"] = ((d.pressure == 1) & (d.time_to_pressure > 2.0)).astype(int)
    d["early_pressure"] = ((d.pressure == 1) & (d.time_to_pressure <= 2.0)).astype(int)
    d = d.drop(columns=["possession_team", "home_team_abbr", "pre_snap_home_score", "pre_snap_visitor_score"])
    d.to_parquet(f"{TAB}/rushes.parquet", index=False)
    t = d.drop_duplicates(["offense", "season"])
    print(d.shape, "missing opp_pfr:", d.opp_pfr.isna().sum(), "| team-seasons:", len(t),
          "| r(pfr, tracked LOO) =", round(t[["opp_pfr", "opp_track"]].corr().iloc[0, 1], 2))
    print(d.groupby("opp_tier", observed=True).agg(rushes=("pressure", "size"), press=("pressure", "mean"), pfr=("opp_pfr", "mean")).round(3))
    print(d.time_to_pressure.describe())
