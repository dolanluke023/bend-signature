"""Step 11. Replication on the whole league: NFL 2021 season (weeks 1-8, Big Data Bowl 2023 data).

Same code, same definitions as step 1 (common.kinematics + common.held_turn): Bend Index = strongest lateral
acceleration held one direction for 0.5 s in the snap -> 2.0 s window x speed during it; Burst = yards in 1.0 s.
Rush = PFF pff_role 'Pass Rush' on a dropback (designed runs excluded). Pressure = PFF hit, hurry or sack
(PFF's definition, so 2021 pressure rates run higher than the NGS-based 2023-25 rates; compare ranks, not levels).
Player role: Edge if most rushes start wide (LEO/REO/OLB/LB alignments), otherwise Interior.
Input: BDB2023_DIR (games.csv, plays.csv, players.csv, pffScoutingData.csv, week1-8.csv)
Outputs: outputs/tables/e_rushes_2021.parquet, e_players_2021.csv, e_rho_2021.csv, e_within_2021.csv,
         e_elite_2021.csv, e_comps.csv
"""
import os, numpy as np, pandas as pd, duckdb
from multiprocessing import Pool
from scipy.stats import spearmanr
from common import TAB, CACHE, ROOT, kinematics, held_turn, BEND_WINDOW, BURST_SEC, MAX_SPEED

B23 = os.environ.get("BDB2023_DIR") or next((p for p in ["/kaggle/input/nfl-big-data-bowl-2023", os.path.join(ROOT, "data", "bdb2023")]
                                              if os.path.exists(os.path.join(p, "pffScoutingData.csv"))), os.path.join(ROOT, "data", "bdb2023"))
EDGE = {"LEO", "REO", "LE", "RE", "LOLB", "ROLB", "LLB", "RLB"}
INTERIOR = {"DLT", "DRT", "NT", "NLT", "NRT"}
MIN_RUSH = 80
WIDE = {"LEO", "REO", "LOLB", "ROLB", "LLB", "RLB"}
SNAP = ("ball_snap", "autoevent_ballsnap")


def one_play(p):
    ev = p.event.values
    sn = np.nonzero(np.isin(ev, SNAP))[0]
    if not len(sn) or len(p) < 15: return None
    ts = p.ts.values; k = kinematics(ts, p.x.values, p.y.values, ts[sn[0]])
    if k.speed.max() > MAX_SPEED or k.t.iloc[-1] < BURST_SEC: return None
    t, sp, al, dist = k.t.values, k.speed.values, k.acc_lat.values, k.dist.values
    i0 = int(np.argmin(np.abs(t))); i1 = int(np.argmin(np.abs(t - BURST_SEC)))
    m = (t >= 0) & (t <= BEND_WINDOW + 1e-6)
    G, V, _ = held_turn(al[m], sp[m])
    return dict(burst=dist[i1] - dist[i0], bend_g=G, bend_v=V, bend_idx=G * V if pd.notna(G) else np.nan)


def per_week(w):
    f = os.path.join(B23, f"week{w}.csv")
    out = []
    d = duckdb.connect().execute(f"""
        select t.gameId, t.playId, t.nflId, epoch_ms(cast(t.time as timestamp))/1000.0 ts, t.x, t.y, t.event
        from read_csv('{f}', nullstr='NA', sample_size=-1) t
        join read_csv('{B23}/pffScoutingData.csv', nullstr='NA', sample_size=-1) s
          on t.gameId = s.gameId and t.playId = s.playId and t.nflId = s.nflId
        where s.pff_role = 'Pass Rush' order by t.gameId, t.playId, t.nflId, t.frameId""").df()
    for (g, pl, n), p in d.groupby(["gameId", "playId", "nflId"], sort=False):
        r = one_play(p)
        if r: out.append(dict(gameId=g, playId=pl, nflId=n, **r))
    return out


if __name__ == "__main__":
    with Pool(4) as pool:
        rows = [r for rr in pool.map(per_week, range(1, 9)) for r in rr]
    R = pd.DataFrame(rows)
    s = pd.read_csv(f"{B23}/pffScoutingData.csv"); plays = pd.read_csv(f"{B23}/plays.csv"); pl = pd.read_csv(f"{B23}/players.csv")
    s = s[s.pff_role == "Pass Rush"]
    s["pressure"] = (s[["pff_hit", "pff_hurry", "pff_sack"]].fillna(0).sum(axis=1) > 0).astype(int)
    s["role"] = np.select([s.pff_positionLinedUp.isin(EDGE), s.pff_positionLinedUp.isin(INTERIOR)], ["Edge", "Interior"], "Other")
    R = R.merge(s[["gameId", "playId", "nflId", "pressure", "role", "pff_positionLinedUp", "pff_sack"]], on=["gameId", "playId", "nflId"])
    R = R.merge(plays[["gameId", "playId", "dropBackType", "passResult"]], on=["gameId", "playId"])
    R = R[(R.role != "Other") & (R.dropBackType != "DESIGNED_RUN") & R.passResult.notna()]
    R.to_parquet(f"{TAB}/e_rushes_2021.parquet", index=False)
    print(len(R), "rushes;", R.nflId.nunique(), "rushers;", R.groupby("role").bend_idx.describe().round(2))

    # PFF alignment labels are finer than NGS's. LE/RE are 4i/5-technique spots that 3-4 tackles live in (Aaron Donald,
    # Calais Campbell), so a player is Edge when most of his rushes start WIDE (LEO/REO/OLB/LB spots), otherwise Interior.
    # Each rush is also compared with rushes from the SAME alignment: bend_adj = role average + (rush Bend - alignment
    # average), so nobody gets credit or blame for where he lines up.
    for c in ["bend_idx", "burst"]:
        R[c + "_dev"] = R[c] - R.groupby("pff_positionLinedUp")[c].transform("mean")
    P = R.groupby("nflId").agg(rushes=("pressure", "size"), press=("pressure", "mean"), sacks=("pff_sack", "sum"), bend_raw=("bend_idx", "mean"),
                               bend_dev=("bend_idx_dev", "mean"), burst_dev=("burst_dev", "mean"),
                               edge=(("role"), lambda x: (x == "Edge").mean())).reset_index()
    P = P.merge(pl[["nflId", "displayName", "officialPosition"]], on="nflId")
    wide = R.pff_positionLinedUp.isin(WIDE).groupby(R.nflId).mean()
    P["role"] = np.where(P.nflId.map(wide) > .5, "Edge", "Interior")
    # role averages (rush-weighted) put the adjusted numbers back on the usual Bend / Burst scale
    rm = R.assign(role_p=R.nflId.map(P.set_index("nflId").role)).groupby("role_p")[["bend_idx", "burst"]].mean()
    P["bend"] = P.role.map(rm.bend_idx) + P.bend_dev; P["burst"] = P.role.map(rm.burst) + P.burst_dev
    P = P[P.rushes >= MIN_RUSH].copy()  # 80 rushes: Bend reaches r = .7 reliability at ~50, so 80 is comfortably stable
    P["bend_pct"] = 100 * P.groupby("role").bend.rank(pct=True); P["press_pct"] = 100 * P.groupby("role").press.rank(pct=True)
    P["bend_rank"] = P.groupby("role").bend.rank(ascending=False).astype(int); P["press_rank"] = P.groupby("role").press.rank(ascending=False, method="min").astype(int)
    P.sort_values(["role", "bend_rank"]).to_csv(f"{TAB}/e_players_2021.csv", index=False)
    rng = np.random.default_rng(21); rows = []
    for r, g in P.groupby("role"):
        rho = spearmanr(g.bend, g.press).statistic
        bs = [spearmanr(x.bend, x.press).statistic for x in (g.sample(len(g), replace=True, random_state=int(rng.integers(1e9))) for _ in range(2000))]
        rows.append(dict(role=r, players=len(g), rho=rho, lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5)))
    print(pd.DataFrame(rows).round(3)); pd.DataFrame(rows).to_csv(f"{TAB}/e_rho_2021.csv", index=False)
    for r, g in P.groupby("role"):
        print(r); print(g.sort_values("bend_rank")[["displayName", "rushes", "bend", "burst", "press", "bend_rank", "press_rank"]].head(15).round(3).to_string(index=False))

    # ---------- same within-player test as step 4, on 2021 league-wide data (PFF pressure labels)
    import statsmodels.formula.api as smf
    D = R.merge(plays[["gameId", "playId", "down", "yardsToGo", "offenseFormation"]], on=["gameId", "playId"])
    D["ytg"] = D.yardsToGo.clip(upper=15); D["shotgun"] = D.offenseFormation.isin(["SHOTGUN", "EMPTY"]).astype(int)
    D = D[D.down.between(1, 4)]
    for v in ["bend_idx", "burst"]:
        D[v + "_z"] = (D[v] - D[v].mean()) / D[v].std()
        D[v + "_b"] = D.groupby("nflId")[v + "_z"].transform("mean"); D[v + "_w"] = D[v + "_z"] - D[v + "_b"]
    W = []
    for name, terms in [("bend", "bend_idx_w + bend_idx_b"), ("bend+burst", "bend_idx_w + bend_idx_b + burst_w + burst_b")]:
        m = smf.logit(f"pressure ~ {terms} + C(pff_positionLinedUp) + C(down) + ytg + shotgun", D).fit(
            disp=0, cov_type="cluster", cov_kwds={"groups": D.nflId.astype("category").cat.codes})
        me = m.get_margeff(at="overall").summary_frame()
        for t in terms.split(" + "):
            W.append(dict(model=name, term=t, pp_per_sd=100 * me.loc[t, "dy/dx"], lo=100 * me.loc[t, "Conf. Int. Low"],
                          hi=100 * me.loc[t, "Cont. Int. Hi."], p=m.pvalues[t], n=int(m.nobs), base=D.pressure.mean()))
    W = pd.DataFrame(W); print(W.round(3)); W.to_csv(f"{TAB}/e_within_2021.csv", index=False)

    # ---------- elite veterans and comps: our 2023-25 rushers placed on the 2021 league scale
    ELITE = ["Myles Garrett", "T.J. Watt", "Maxx Crosby", "Micah Parsons", "Nick Bosa", "Aaron Donald", "Jeffery Simmons"]
    E = P[P.displayName.isin(ELITE)][["displayName", "role", "rushes", "bend", "burst", "press", "bend_pct", "press_pct"]]
    print(E.round(3).to_string(index=False)); E.to_csv(f"{TAB}/e_elite_2021.csv", index=False)
    ours = pd.read_csv(f"{TAB}/r_rankings.csv"); ours = ours[ours.rushes >= 250]
    C = []
    for _, o in ours.iterrows():
        v = P[P.role == o.role]
        dist = np.hypot((v.bend - o.bend) / v.bend.std(), (v.burst - o.burst) / v.burst.std())
        near = v.loc[dist.nsmallest(3).index]
        C.append(dict(display_name=o.display_name, role=o.role, rushes=o.rushes, bend=o.bend, burst=o.burst,
                      pct_2021=100 * (v.bend < o.bend).mean(), comp1=near.displayName.iloc[0], comp2=near.displayName.iloc[1],
                      comp3=near.displayName.iloc[2], comp1_press_pct=near.press_pct.iloc[0]))
    C = pd.DataFrame(C).sort_values(["role", "bend"], ascending=[True, False]); C.to_csv(f"{TAB}/e_comps.csv", index=False)
    print(C.round(2).to_string(index=False))
