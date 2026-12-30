"""Step 7. Combine -> NFL linkage. Does the Bend Signature see pass rushers the draft missed?

Unit: player with >= 100 NFL rushes and a Bend Signature (Drill Burst + Run-the-Hoop Bend G).
NFL outcomes are z-scored within role (edge vs edge, interior vs interior):
   nfl_proe_z   opponent-adjusted pressure (pressure over expected)
   nfl_bend_z   game Bend Index;  nfl_bb_z  game Burst-Bend
Models (OLS, 2,000-draw bootstrap CIs, leave-one-out cross-validated R^2):
   draft slot only (log pick) | Bend Signature only | draft slot + Bend Signature (+ weight)
Identical-axes view: Combine percentile (Bend Signature among all Combine DL) vs NFL percentile
(game Burst-Bend among players of his role), both on 0-100.
Outputs: outputs/tables/c_link_models.csv, c_players.csv
"""
import numpy as np, pandas as pd, statsmodels.formula.api as smf
from common import TAB, RAW_DIR, rank_groups

rng = np.random.default_rng(11)
d = pd.read_parquet(f"{TAB}/rushes_xp.parquet")
c = pd.read_csv(f"{TAB}/combine_players.csv")
nm = pd.read_csv(f"{RAW_DIR}/players.csv")[["nfl_id", "display_name", "draft_year", "draft_overall_pick"]]
c["cbs_pct"] = 100 * c.bend_signature.rank(pct=True)          # among ALL Combine DL (2023-2025)
c["burst_pct"] = 100 * c.drill_burst.rank(pct=True)
c["hoop_pct"] = 100 * c.hoop_g.rank(pct=True)
P = d.groupby("nfl_id").agg(rushes=("pressure", "size"), edge=("edge", "mean"), bend=("bend_idx", "mean"),
                            burst=("burst", "mean"), press=("pressure", "mean"), xp=("xp", "mean"), proe=("proe", "mean")).reset_index()
P = P[P.rushes >= 100].merge(c, on="nfl_id").merge(nm, on="nfl_id")
P["role"] = np.where(P.edge >= .5, "Edge", "Interior")
for v in ["bend", "burst", "proe"]:
    P[f"nfl_{v}_z"] = P.groupby("role")[v].transform(lambda s: (s - s.mean()) / s.std())
P["nfl_bb_z"] = (P.nfl_bend_z + P.nfl_burst_z) / 2
P["nfl_bb_pct"] = 100 * P.groupby("role").nfl_bb_z.rank(pct=True)
P["nfl_proe_pct"] = 100 * P.groupby("role").proe.rank(pct=True)
P["pick"] = P.draft_overall_pick.fillna(262)                       # undrafted = after the last pick
P["log_pick"] = np.log(P.pick)
P["pick_pct"] = 100 * (1 - P.pick.rank(pct=True))                  # 100 = drafted earliest in this sample
for v in ["bend_signature", "combine_weight", "log_pick"]:
    P[v + "_z"] = (P[v] - P[v].mean()) / P[v].std()
P = P.dropna(subset=["bend_signature"])
P.to_csv(f"{TAB}/c_players.csv", index=False)

models = {"Draft slot only": "log_pick_z", "Bend Signature only": "bend_signature_z",
          "Draft slot + Bend Signature": "log_pick_z + bend_signature_z",
          "Draft slot + Bend Signature + weight": "log_pick_z + bend_signature_z + combine_weight_z"}
rows = []
for y in ["nfl_proe_z", "nfl_bend_z", "nfl_bb_z"]:
    for name, f in models.items():
        m = smf.ols(f"{y} ~ {f}", P).fit()
        pred = np.array([smf.ols(f"{y} ~ {f}", P.drop(i)).fit().predict(P.loc[[i]]).iloc[0] for i in P.index])
        loo_r2 = 1 - ((P[y] - pred) ** 2).sum() / ((P[y] - P[y].mean()) ** 2).sum()
        row = dict(outcome=y, model=name, n=int(m.nobs), r2=m.rsquared, loo_r2=loo_r2)
        if "bend_signature_z" in f:
            bs = [smf.ols(f"{y} ~ {f}", P.sample(len(P), replace=True, random_state=int(rng.integers(1e9)))).fit()
                  .params["bend_signature_z"] for _ in range(2000)]
            row.update(cbs_beta=m.params["bend_signature_z"], cbs_lo=np.percentile(bs, 2.5), cbs_hi=np.percentile(bs, 97.5),
                       cbs_p=m.pvalues["bend_signature_z"])
        if "log_pick_z" in f:
            row.update(pick_beta=m.params["log_pick_z"], pick_p=m.pvalues["log_pick_z"])
        rows.append(row)
R = pd.DataFrame(rows); R.to_csv(f"{TAB}/c_link_models.csv", index=False)
print(R.round(3).to_string())
# thirds of the Bend Signature -> NFL outcomes
P["cbs_third"] = rank_groups(P.bend_signature, 3, labels=["Bottom third", "Middle third", "Top third"])
print(P.groupby("cbs_third", observed=True).agg(n=("nfl_id", "size"), press=("press", "mean"), proe=("proe", "mean"),
                                                bb_pct=("nfl_bb_pct", "median"), pick=("pick", "median")).round(3))
print(P[["display_name", "role", "pick", "cbs_pct", "nfl_bb_pct", "nfl_proe_pct", "press"]].sort_values("cbs_pct", ascending=False).round(1).to_string(index=False))
