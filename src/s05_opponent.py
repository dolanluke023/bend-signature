"""Step 5. Opponent pass protection: does Bend still win against good offensive lines?

 1 Expected pressure (xP) for every rush from situation + opponent protection only (no player info):
   logistic model on down, distance, shotgun, score, season, alignment and a spline of the opponent's
   season pressure-allowed rate. Pressure Over Expected (PrOE) = pressure - xP.
   Opponent-adjusted pressure rate = league pressure rate + player's mean PrOE.
 2 Bend x opponent: (a) pressure by rush Bend Index fifth within each opponent tier,
   (b) hybrid model with bend x opponent interaction, (c) does a player's Bend Index itself drop
   against strong protection units (within-player OLS)?
 3 Player splits vs Strong / Average / Weak protection units (rushes, pressure, xP, Wilson 95% CI).
Outputs: outputs/tables/o_*.csv and outputs/tables/rushes_xp.parquet
"""
import numpy as np, pandas as pd, statsmodels.formula.api as smf
from statsmodels.stats.proportion import proportion_confint
from common import TAB, RAW_DIR, rank_groups

d = pd.read_parquet(f"{TAB}/rushes.parquet")
d["role"] = np.where(d.edge == 1, "Edge", "Interior")
d["opp_z"] = (d.opp_pfr - d.opp_pfr.mean()) / d.opp_pfr.std()
for v in ["bend_idx", "burst"]:
    d[v + "_z"] = (d[v] - d[v].mean()) / d[v].std()
    d[v + "_b"] = d.groupby("nfl_id")[v + "_z"].transform("mean")
    d[v + "_w"] = d[v + "_z"] - d[v + "_b"]
names = pd.read_csv(f"{RAW_DIR}/players.csv")[["nfl_id", "display_name", "draft_overall_pick", "draft_year"]]

# 1 expected pressure
xm = smf.logit("pressure ~ edge + C(down) + ytg + shotgun + score_diff_off + C(season) + cr(opp_pfr, df=3)", d).fit(disp=0)
d["xp"] = xm.predict(d)
d["proe"] = d.pressure - d.xp
d.to_parquet(f"{TAB}/rushes_xp.parquet", index=False)

# team table
tm = d.groupby(["offense", "season"]).agg(opp_pfr=("opp_pfr", "first"), opp_track=("opp_track", "mean"),
                                         tier=("opp_tier", "first"), rushes=("pressure", "size"),
                                         press_vs=("pressure", "mean")).reset_index()
tm.sort_values(["season", "opp_pfr"]).to_csv(f"{TAB}/o_team_protection.csv", index=False)

# 2a bend fifth x tier
d["bend_q"] = d.groupby("role").bend_idx.transform(lambda s: rank_groups(s, 5).astype(int) + 1)
grid = d.groupby(["role", "opp_tier", "bend_q"], observed=True).agg(rushes=("pressure", "size"), press=("pressure", "mean"),
                                                                     xp=("xp", "mean")).reset_index()
grid.to_csv(f"{TAB}/o_bend_by_tier.csv", index=False)
print(grid.pivot_table(index=["role", "bend_q"], columns="opp_tier", values="press", observed=True).round(3))

# 2b interaction
CT = "edge + C(down) + ytg + shotgun + score_diff_off + C(season)"
cl = {"groups": d.nfl_id.astype("category").cat.codes}
mi = smf.logit(f"pressure ~ (bend_idx_w + bend_idx_b) * opp_z + {CT}", d).fit(disp=0, cov_type="cluster", cov_kwds=cl)
inter = pd.DataFrame({"term": mi.params.index, "coef": mi.params.values, "odds_ratio": np.exp(mi.params.values),
                      "p": mi.pvalues.values}).query("term.str.contains('bend|opp')", engine="python")
inter.to_csv(f"{TAB}/o_interaction.csv", index=False); print(inter.round(4))
# relative lift of a +1 SD within-player bend vs each tier (marginal, model-based)
lift = []
for tier, s in d.groupby("opp_tier", observed=True):
    base = mi.predict(s).mean()
    up = mi.predict(s.assign(bend_idx_w=s.bend_idx_w + 1)).mean()
    lift.append(dict(tier=tier, base=base, plus1sd=up, pp=100 * (up - base), rel=up / base - 1))
pd.DataFrame(lift).to_csv(f"{TAB}/o_lift_by_tier.csv", index=False); print(pd.DataFrame(lift).round(3))

# 2c does bend itself drop vs strong pass pro?
mb = smf.ols(f"bend_idx ~ opp_z + C(nfl_id) + {CT}", d).fit(cov_type="cluster", cov_kwds=cl)
mbt = smf.ols(f"bend_idx ~ C(opp_tier) + C(nfl_id) + {CT}", d).fit(cov_type="cluster", cov_kwds=cl)
bt = pd.DataFrame([dict(term="opp_z (per SD more pressure allowed)", coef=mb.params["opp_z"], lo=mb.conf_int().loc["opp_z", 0],
                        hi=mb.conf_int().loc["opp_z", 1], p=mb.pvalues["opp_z"])] +
                  [dict(term=t, coef=mbt.params[t], lo=mbt.conf_int().loc[t, 0], hi=mbt.conf_int().loc[t, 1], p=mbt.pvalues[t])
                   for t in mbt.params.index if "opp_tier" in t])
bt.to_csv(f"{TAB}/o_bend_vs_opp.csv", index=False); print(bt.round(4))

# 3 player x tier splits
pl = d.groupby("nfl_id").agg(rushes=("pressure", "size"), edge=("edge", "mean"), bend=("bend_idx", "mean")).reset_index()
pl = pl[pl.rushes >= 100]
pl["role"] = np.where(pl.edge >= .5, "Edge", "Interior")
pl["bend_pct_role"] = pl.groupby("role").bend.rank(pct=True)
sp = d[d.nfl_id.isin(pl.nfl_id)].groupby(["nfl_id", "opp_tier"], observed=True).agg(
    rushes=("pressure", "size"), press=("pressure", "mean"), xp=("xp", "mean"), bend=("bend_idx", "mean"),
    pressures=("pressure", "sum")).reset_index()
ci = proportion_confint(sp.pressures, sp.rushes, method="wilson")
sp["lo"], sp["hi"] = ci
sp = sp.merge(pl[["nfl_id", "role", "bend_pct_role"]], on="nfl_id").merge(names, on="nfl_id")
sp.to_csv(f"{TAB}/o_player_by_tier.csv", index=False)
# bend thirds (player level, within role) x tier
pl["bend_third"] = pd.cut(pl.bend_pct_role, [0, 1 / 3, 2 / 3, 1], labels=["Low bend", "Mid bend", "High bend"])
g3 = d.merge(pl[["nfl_id", "bend_third"]], on="nfl_id").groupby(["bend_third", "opp_tier"], observed=True).agg(
    players=("nfl_id", "nunique"), rushes=("pressure", "size"), press=("pressure", "mean"), xp=("xp", "mean"),
    pressures=("pressure", "sum")).reset_index()
g3["lo"], g3["hi"] = proportion_confint(g3.pressures, g3.rushes, method="wilson")
g3.to_csv(f"{TAB}/o_bendthird_by_tier.csv", index=False); print(g3.round(3))
chop = sp[sp.display_name.str.contains("Robinson") & (sp.role == "Edge")]
print(chop[["display_name", "opp_tier", "rushes", "press", "xp", "lo", "hi", "bend"]].round(3))
