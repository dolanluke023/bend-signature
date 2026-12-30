"""Step 6. Definitive edge and interior rankings + the "early signal" test.

Players with >= 100 rushes (2023-2025 regular season). Role = where he lined up on most rushes.
  bend      mean Bend Index, 95% CI from resampling his rushes (2,000 bootstrap draws)
  burst     mean Burst (yd in first 1.0 s)
  burst_bend  mean of z(Burst) and z(Bend Index), z taken among players of the same role
  press     raw pressure rate;  xp  expected pressure (situation + opponent);  proe = press - xp
  adj_press opponent-adjusted pressure rate = league rate + proe
  adj_press_eb  adj_press shrunk toward the league rate by its reliability (empirical Bayes),
                so a 120-rush player is not ranked on noise
Early-signal test: after a player's first k rushes (chronological), which number best predicts his
pressure rate on ALL his later rushes: his Bend Index so far, Burst so far, or pressure rate so far?
Outputs: outputs/tables/r_rankings.csv, r_rank_corr.csv, r_early_signal.csv
"""
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from common import TAB, RAW_DIR

rng = np.random.default_rng(7)
d = pd.read_parquet(f"{TAB}/rushes_xp.parquet")
names = pd.read_csv(f"{RAW_DIR}/players.csv")[["nfl_id", "display_name", "nfl_position", "draft_year", "draft_overall_pick"]]
league = d.pressure.mean()

g = d.groupby("nfl_id")
P = g.agg(rushes=("pressure", "size"), games=("game_id", "nunique"), edge=("edge", "mean"), bend=("bend_idx", "mean"),
          bend_sd=("bend_idx", "std"), bend_p10=("bend_idx", lambda s: s.quantile(.1)), bend_p90=("bend_idx", lambda s: s.quantile(.9)),
          burst=("burst", "mean"), burst_sd=("burst", "std"), press=("pressure", "mean"), xp=("xp", "mean"),
          proe=("proe", "mean"), sacks=("sack", "sum"), pressures=("pressure", "sum")).reset_index()
P = P[P.rushes >= 100].copy()
P["role"] = np.where(P.edge >= .5, "Edge", "Interior")
P["adj_press"] = P.role.map(d.groupby(np.where(d.edge == 1, "Edge", "Interior")).pressure.mean()) + P.proe
# empirical-Bayes shrinkage of adjusted pressure within role (method of moments)
for r, s in P.groupby("role"):
    w = s.rushes; sampling = (s.press * (1 - s.press) / w).mean()
    vb = max(s.adj_press.var() - sampling, 1e-6)
    rel = vb / (vb + s.press * (1 - s.press) / w)
    P.loc[s.index, "adj_press_eb"] = s.adj_press.mean() + rel * (s.adj_press - s.adj_press.mean())
    P.loc[s.index, "press_reliability"] = rel
# bootstrap CIs of bend
lo, hi = [], []
for nid in P.nfl_id:
    v = d.loc[d.nfl_id == nid, "bend_idx"].values
    bs = rng.choice(v, (2000, len(v))).mean(1)
    lo.append(np.percentile(bs, 2.5)); hi.append(np.percentile(bs, 97.5))
P["bend_lo"], P["bend_hi"] = lo, hi
for c in ["bend", "burst"]:
    P[f"z_{c}"] = P.groupby("role")[c].transform(lambda s: (s - s.mean()) / s.std())
P["burst_bend"] = (P.z_bend + P.z_burst) / 2
# pressure vs strong protection units
st = d[d.opp_tier == "Strong"].groupby("nfl_id").agg(rushes_strong=("pressure", "size"), press_strong=("pressure", "mean"),
                                                      proe_strong=("proe", "mean"))
P = P.merge(st, on="nfl_id", how="left").merge(names, on="nfl_id")
for c, asc in [("bend", False), ("burst_bend", False), ("adj_press_eb", False), ("press", False)]:
    P[f"rank_{c}"] = P.groupby("role")[c].rank(ascending=asc, method="min").astype(int)
P = P.sort_values(["role", "rank_bend"])
P.to_csv(f"{TAB}/r_rankings.csv", index=False)

rc = []
for r, s in P.groupby("role"):
    for x in ["bend", "burst", "burst_bend"]:
        for y in ["press", "adj_press", "press_strong"]:
            rho = spearmanr(s[x], s[y], nan_policy="omit").statistic
            bs = []
            for b in range(2000):
                ss = s.sample(len(s), replace=True, random_state=int(rng.integers(1e9)))
                bs.append(spearmanr(ss[x], ss[y], nan_policy="omit").statistic)
            top10 = len(set(s.nsmallest(10, f"rank_{'bend' if x=='bend' else 'burst_bend' if x=='burst_bend' else 'bend'}").nfl_id)
                        & set(s.nlargest(10, y).nfl_id)) if x != "burst" else np.nan
            rc.append(dict(role=r, metric=x, outcome=y, players=len(s), spearman=rho, lo=np.percentile(bs, 2.5),
                           hi=np.percentile(bs, 97.5), top10_overlap=top10))
rc = pd.DataFrame(rc); rc.to_csv(f"{TAB}/r_rank_corr.csv", index=False)
print(rc.round(3).to_string())
cols = ["display_name", "draft_overall_pick", "rushes", "bend", "bend_lo", "bend_hi", "burst", "burst_bend", "press", "adj_press_eb",
        "press_strong", "rank_bend", "rank_adj_press_eb"]
for r, s in P.groupby("role"):
    print(r); print(s[cols].head(12).round(3).to_string(index=False))

# ---------------- early-signal test
d = d.sort_values(["nfl_id", "season", "week", "game_id", "play_id"])
d["k"] = d.groupby("nfl_id").cumcount()
d["role_all"] = d.groupby("nfl_id").edge.transform("mean").ge(.5).map({True: "Edge", False: "Interior"})
out = []
for k in [25, 50, 75, 100, 150, 200]:
    first = d[d.k < k].groupby("nfl_id").agg(bend=("bend_idx", "mean"), burst=("burst", "mean"), press=("pressure", "mean"),
                                             proe=("proe", "mean"), role=("role_all", "first"))
    later = d[d.k >= k].groupby("nfl_id").agg(n_later=("pressure", "size"), press_later=("pressure", "mean"),
                                              proe_later=("proe", "mean"))
    j = first.join(later, how="inner")
    j = j[j.n_later >= 100]
    for c in ["bend", "burst", "press", "proe", "press_later", "proe_later"]:
        j[c + "_z"] = j.groupby("role")[c].transform(lambda s: (s - s.mean()) / s.std())
    for lab, x in [("Bend Index so far", "bend_z"), ("Burst so far", "burst_z"), ("Pressure rate so far", "press_z")]:
        r_ = np.corrcoef(j[x], j.press_later_z)[0, 1]
        bs = []
        for b in range(1000):
            s = j.sample(len(j), replace=True, random_state=int(rng.integers(1e9)))
            bs.append(np.corrcoef(s[x], s.press_later_z)[0, 1])
        out.append(dict(k=k, predictor=lab, r=r_, lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), players=len(j)))
out = pd.DataFrame(out); out.to_csv(f"{TAB}/r_early_signal.csv", index=False)
print(out.pivot(index="k", columns="predictor", values="r").round(3)); print(out.groupby("k").players.first())
