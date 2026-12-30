"""Step 2. Combine metrics for every Combine DL (one row per drill rep, then one row per player).

  drill_burst  z   speed 1.0 s after first motion, z-scored within each DL position drill
                   (40, shuttle, 3-cone excluded), averaged over all his reps   -> "can he explode"
  hoop_g       yd/s^2  best lateral acceleration held one direction for 0.5 s in Run the Hoop
  hoop_v       yd/s    speed carried during it (same rep)
  hoop_idx     Combine Bend Index = hoop_g x hoop_v (same definition as the game Bend Index)
  bend_signature = mean(z(drill_burst), z(hoop_g))  -- the Combine partner of the game metrics
Outputs: outputs/tables/combine_reps.parquet, outputs/tables/combine_players.csv
"""
import numpy as np, pandas as pd, duckdb
from common import RAW_DIR, TAB, kinematics, held_turn, ONSET_SPEED, BURST_SEC, zscore

NON_POSITION = ["FORTY_YARD_DASH", "SHORT_SHUTTLE", "THREE_CONE_DRILL"]
REP = ["draft_year", "event_id", "nfl_id", "drill_name", "attempt"]


def rep_metrics(p):
    ts = p.ts.values
    k = kinematics(ts, p.x.values, p.y.values, ts[0])
    t, sp, dist = k.t.values, k.speed.values, k.dist.values
    out = dict(n_frames=len(t), max_speed=sp.max())
    ks = min(int(1.5 * 10), len(sp) - 1)
    ib = int(np.argmin(sp[:ks + 1]))                      # slowest moment in the first 1.5 s
    up = np.nonzero(sp[ib:] >= ONSET_SPEED)[0]
    if len(up):
        j = ib + up[0]
        t_on = t[j - 1] + (ONSET_SPEED - sp[j - 1]) / (sp[j] - sp[j - 1]) * 0.1 if j > 0 and sp[j] != sp[j - 1] else t[j]
        if t_on + BURST_SEC <= t[-1]:
            out["start_speed_1s"] = float(np.interp(t_on + BURST_SEC, t, sp))
            out["start_dist_1s"] = float(np.interp(t_on + BURST_SEC, t, dist) - np.interp(t_on, t, dist))
    G, V, _ = held_turn(k.acc_lat.values, sp)
    out.update(held_g=G, held_v=V)
    return out


if __name__ == "__main__":
    con = duckdb.connect()
    d = con.execute(f"""
        select t.draft_year, t.event_id, t.nfl_id, t.drill_name, t.attempt, epoch_ms(t.time)/1000.0 ts, t.x, t.y
        from read_csv('{RAW_DIR}/combine_tracking.csv', nullstr='NA', sample_size=-1) t
        join read_csv('{RAW_DIR}/combine_results.csv', nullstr='NA', sample_size=-1) c using (nfl_id)
        where t.entity_type = 'PLAYER' and c.combine_position = 'DL'
        order by t.nfl_id, t.event_id, t.drill_name, t.attempt, t.time""").df()
    rows = []
    for key, p in d.groupby(REP, sort=False):
        if len(p) >= 8:
            rows.append({**dict(zip(REP, key)), **rep_metrics(p)})
    R = pd.DataFrame(rows)
    R.to_parquet(f"{TAB}/combine_reps.parquet", index=False)

    pos = R[~R.drill_name.isin(NON_POSITION)].copy()
    pos["burst_z"] = pos.groupby("drill_name").start_speed_1s.transform(zscore)
    burst = pos.groupby("nfl_id").agg(drill_burst=("burst_z", "mean"), burst_reps=("burst_z", "count"))
    hoop = R[R.drill_name == "RUN_THE_HOOP_DRILL"]
    best = hoop.loc[hoop.groupby("nfl_id").held_g.idxmax()].set_index("nfl_id")
    hp = pd.DataFrame({"hoop_g": best.held_g, "hoop_v": best.held_v, "hoop_reps": hoop.groupby("nfl_id").size()})
    hp["hoop_idx"] = hp.hoop_g * hp.hoop_v
    P = burst.join(hp, how="outer")
    cr = pd.read_csv(f"{RAW_DIR}/combine_results.csv").set_index("nfl_id")
    P = P.join(cr[["combine_height", "combine_weight", "arm_length", "ten_yd_split", "forty", "vertical",
                   "broad_jump", "three_cone", "short_shuttle", "ngs_athleticism_score"]])
    P["bend_signature"] = pd.concat([zscore(P.drill_burst), zscore(P.hoop_g)], axis=1).mean(axis=1, skipna=False)
    P.reset_index().to_csv(f"{TAB}/combine_players.csv", index=False)
    print(len(R), "reps;", len(P), "players;", P[["drill_burst", "hoop_g", "hoop_idx", "bend_signature"]].describe().round(3))
