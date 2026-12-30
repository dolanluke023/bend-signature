"""Step 1. One row per DL pass rush (nfl_id x game_id x play_id), regular season 2023-2025.

Rush = player_play row with blitzing == True on a dropback (pass_result present), lined up EDGE or
INTERIOR_LINE, for every player whose Combine position was DL. Metrics from raw x, y, time:

  burst     yd      path distance covered in the first 1.0 s after the snap ("explode")
  bend_g    yd/s^2  lateral acceleration held in one direction for 0.5 s, snap -> 2.0 s
  bend_v    yd/s    speed carried during that same half second
  bend_idx  yd^2/s^3  BEND INDEX = bend_g x bend_v  ("turn hard WITHOUT slowing down")
  bend_t    s       when that half second starts (after the snap)
  bend_in   0/1     the held turn bends TOWARD the middle of the field (inside, toward the QB)
  bend_idx_pp       Bend Index measured only before the pressure / throw (timing robustness)
Output: outputs/tables/rush_plays.parquet
"""
import numpy as np, pandas as pd, duckdb
from multiprocessing import Pool
from common import (RAW_DIR, TAB, CACHE, track_file, kinematics, held_turn, SNAP_EVENTS, RELEASE_EVENTS,
                    BEND_WINDOW, BURST_SEC, MAX_SPEED, SUS, INJURY_EXCLUDE)
import os

FIELD_MID_Y = 53.3 / 2


def rushes():
    pp = pd.read_csv(f"{RAW_DIR}/player_play.csv", low_memory=False)
    g = pd.read_csv(f"{RAW_DIR}/games.csv")
    cr = pd.read_csv(f"{RAW_DIR}/combine_results.csv")
    dl = set(cr.loc[cr.combine_position == "DL", "nfl_id"])
    pp = pp.merge(g[["game_id", "season", "season_type", "week", "home_team_abbr", "visitor_team_abbr"]], on="game_id")
    r = pp[(pp.season_type == "REG") & pp.nfl_id.isin(dl) & (pp.blitzing == True) & pp.pass_result.notna()
           & pp.lined_up_position.isin(["EDGE", "INTERIOR_LINE"])].copy()
    for nid, season, wk in INJURY_EXCLUDE:
        r = r[~((r.nfl_id == nid) & (r.season == season) & (r.week >= wk))]
    r["pressure"] = r.time_to_pressure.notna().astype(int)
    r["offense"] = r.possession_team.replace({"LAR": "LA"})
    return r


def per_player(args):
    nid, keys = args
    f = duckdb.connect().execute(
        f"select * from read_parquet('{CACHE}/dl_frames.parquet') where nfl_id={nid} order by game_id, play_id, ts").df()
    keys = keys.set_index(["game_id", "play_id"])
    out = []
    for (gid, pid), p in f.groupby(["game_id", "play_id"], sort=False):
        if (gid, pid) not in keys.index or len(p) < 15:
            continue
        ev = p.event.values
        sn = np.nonzero(np.isin(ev, SNAP_EVENTS))[0]
        if not len(sn):
            continue
        ts = p.ts.values
        k = kinematics(ts, p.x.values, p.y.values, ts[sn[0]])
        if k.speed.max() > MAX_SPEED or k.t.iloc[-1] < BURST_SEC:
            continue
        t, sp, al, dist = k.t.values, k.speed.values, k.acc_lat.values, k.dist.values
        i0 = int(np.argmin(np.abs(t))); i1 = int(np.argmin(np.abs(t - BURST_SEC)))
        rel = np.nonzero(np.isin(ev, RELEASE_EVENTS))[0]
        rel = rel[rel > sn[0]]
        t_rel = ts[rel[0]] - ts[sn[0]] if len(rel) else t[-1]
        tp = keys.loc[(gid, pid), "time_to_pressure"]
        row = dict(nfl_id=nid, game_id=gid, play_id=pid, t_release=t_rel, t_clip=t[-1],
                   x0=k.x.values[i0], y0=k.y.values[i0], burst=dist[i1] - dist[i0], speed_1s=sp[i1])
        for tag, te in (("", BEND_WINDOW), ("_pp", min(BEND_WINDOW, t_rel, tp if pd.notna(tp) else np.inf))):
            m = (t >= 0) & (t <= te + 1e-6)
            G, V, j = held_turn(al[m], sp[m])
            row[f"bend_g{tag}"], row[f"bend_v{tag}"] = G, V
            row[f"bend_idx{tag}"] = G * V if pd.notna(G) else np.nan
            if tag == "" and j >= 0:
                idx = np.nonzero(m)[0][j:j + SUS]
                row["bend_t"] = t[idx[0]]
                # direction of the held turn: y-component of the lateral acceleration vs side of the field
                vx, vy = np.gradient(k.x.values, 0.1)[idx], np.gradient(k.y.values, 0.1)[idx]
                sgn = np.sign(np.mean(al[idx]))           # + = clockwise
                ny = -vx / np.maximum(np.hypot(vx, vy), 0.05) * sgn   # y-part of the unit vector the path bends toward
                row["bend_in"] = int(np.sign(np.mean(ny)) == np.sign(FIELD_MID_Y - k.y.values[idx].mean()))
                row["bend_y"] = k.y.values[idx].mean()
        out.append(row)
    return out


if __name__ == "__main__":
    r = rushes()
    ids = sorted(r.nfl_id.unique())
    cache = f"{CACHE}/dl_frames.parquet"
    if not os.path.exists(cache):
        idl = ",".join(map(str, ids))
        src = " union all ".join(
            f"select game_id, play_id, nfl_id, epoch_ms(time)/1000.0 as ts, x, y, event "
            f"from read_csv('{track_file(s)}', nullstr='NA', sample_size=-1) where nfl_id in ({idl})" for s in (2023, 2024, 2025))
        duckdb.connect().execute(f"copy (select * from ({src}) order by nfl_id, game_id, play_id, ts) to '{cache}' (format parquet)")
        print("frame cache built", flush=True)
    tasks = [(int(n), r.loc[r.nfl_id == n, ["game_id", "play_id", "time_to_pressure"]]) for n in ids]
    with Pool(min(4, os.cpu_count())) as pool:
        rows = [x for xs in pool.imap(per_player, tasks) for x in xs]
    keep = ["nfl_id", "game_id", "play_id", "season", "week", "offense", "team_abbr", "lined_up_position", "down",
            "yards_to_go", "quarter", "offense_formation", "dropback_duration", "time_to_pressure", "quick_pressure",
            "unblocked_pressure", "sack", "player_get_off", "expected_points_added", "pressure", "play_nullified_by_penalty"]
    d = pd.DataFrame(rows).merge(r[keep], on=["nfl_id", "game_id", "play_id"], how="left")
    d["edge"] = (d.lined_up_position == "EDGE").astype(int)
    d.to_parquet(f"{TAB}/rush_plays.parquet", index=False)
    print(d.shape, d.nfl_id.nunique(), "players")
    print(d[["burst", "bend_g", "bend_v", "bend_idx", "bend_idx_pp", "bend_t", "bend_in", "pressure"]].describe().T.round(3))
