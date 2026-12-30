"""Step 10. Forecasting, value (EPS) and the Combine-measure comparison.

 A  Forecast test. Two real decision points: mid-season (weeks 1-9 -> weeks 10-18, 40+ rushes each half) and
    off-season (season -> next season, 50+ rushes each). Inputs z-scored within role and period.
    Does Bend predict FUTURE pressure as well as current pressure does, and does it add to it?
    Tie-breaker: within each third of current pressure, higher-Bend players vs lower-Bend players later.
 B  Value of +1 SD. Player-level slope of pressure on career Bend (per SD within role), turned into extra pressures,
    sacks and expected points over a 400-rush season.
 C  EPS = Expected Points Subtracted.
      play EPS     = -(offense EPA on the play - that offense's season EPA per dropback, leaving this game out)
      pressure EPS = pressures over expected x EP value of a pressure (from the data) -> per 100 rushes and per season
    Mediation: does Bend's effect on EPS run through pressure?
 D  Why Bend stabilises faster: per-rush noise vs true between-player spread, for Bend and pressure.
 E  Every Combine measure vs NFL opponent-adjusted pressure (Spearman), incl. the Bend Signature.
Outputs: outputs/tables/f_*.csv
"""
import itertools, numpy as np, pandas as pd, statsmodels.formula.api as smf
from scipy.stats import spearmanr
from common import TAB, RAW_DIR, rank_groups

rng = np.random.default_rng(10)
d = pd.read_parquet(f"{TAB}/rushes_xp.parquet")
d["role"] = np.where(d.edge == 1, "Edge", "Interior")
names = pd.read_csv(f"{RAW_DIR}/players.csv")[["nfl_id", "display_name"]]


# ---------------- A forecast
def agg(x):
    return x.groupby("nfl_id").agg(n=("pressure", "size"), press=("pressure", "mean"), proe=("proe", "mean"),
                                   bend=("bend_idx", "mean"), edge=("edge", "mean"))


J = []
for s in [2023, 2024, 2025]:
    for kind, a, b, mn in [("Mid-season", d[(d.season == s) & (d.week <= 9)], d[(d.season == s) & (d.week >= 10)], 40),
                           ("Off-season", d[d.season == s], d[d.season == s + 1], 50)]:
        if b.empty: continue
        j = agg(a).join(agg(b), rsuffix="_f", how="inner")
        j = j[(j.n >= mn) & (j.n_f >= mn)].reset_index(); j["design"] = kind; j["period"] = f"{kind} {s}"; J.append(j)
J = pd.concat(J, ignore_index=True)
J["role"] = np.where(J.edge >= .5, "Edge", "Interior")
for c in ["press", "bend", "press_f", "proe_f"]:
    J[c + "_z"] = J.groupby(["role", "period"])[c].transform(lambda s: (s - s.mean()) / s.std())
res = []
for y in ["press_f_z", "proe_f_z"]:
    for nm, f in [("Current pressure", "press_z"), ("Current Bend Index", "bend_z"), ("Both", "press_z + bend_z")]:
        m = smf.ols(f"{y} ~ {f} + C(design)", J).fit(cov_type="cluster", cov_kwds={"groups": J.nfl_id})
        r = dict(outcome=y, predictors=nm, n=len(J), players=J.nfl_id.nunique(), r2=m.rsquared - smf.ols(f"{y} ~ C(design)", J).fit().rsquared)
        for t in ["press_z", "bend_z"]:
            if t in m.params: r.update({f"b_{t}": m.params[t], f"lo_{t}": m.conf_int().loc[t, 0], f"hi_{t}": m.conf_int().loc[t, 1], f"p_{t}": m.pvalues[t]})
        res.append(r)
pd.DataFrame(res).to_csv(f"{TAB}/f_forecast_models.csv", index=False); print(pd.DataFrame(res).round(3).to_string())
J["press_third"] = J.groupby(["role", "period"]).press.transform(lambda s: rank_groups(s, 3, labels=["Low", "Mid", "High"]))
J["bend_half"] = np.where(J.groupby(["role", "period", "press_third"]).bend.transform(lambda s: s > s.median()), "Higher Bend", "Lower Bend")
tb = J.groupby(["press_third", "bend_half"], observed=True).agg(n=("nfl_id", "size"), press_now=("press", "mean"), press_future=("press_f", "mean"),
                                                                 bend=("bend", "mean")).reset_index()
# bootstrap CI of the future gap (higher - lower Bend) pooled over thirds, resampling players
ids = J.nfl_id.unique(); g = {k: v for k, v in J.groupby("nfl_id")}; gaps = []
for _ in range(2000):
    s = pd.concat([g[i] for i in rng.choice(ids, len(ids))])
    gaps.append((s[s.bend_half == "Higher Bend"].press_f - s[s.bend_half == "Higher Bend"].press).mean()
                - (s[s.bend_half == "Lower Bend"].press_f - s[s.bend_half == "Lower Bend"].press).mean())
tb.attrs = {}
tb.to_csv(f"{TAB}/f_tiebreaker.csv", index=False)
chg = J.groupby("bend_half").apply(lambda x: (x.press_f - x.press).mean(), include_groups=False)
pd.DataFrame([dict(change_higher=chg["Higher Bend"], change_lower=chg["Lower Bend"], gap=chg["Higher Bend"] - chg["Lower Bend"],
                   gap_lo=np.percentile(gaps, 2.5), gap_hi=np.percentile(gaps, 97.5), decision_points=len(J))]).to_csv(f"{TAB}/f_tiebreaker_change.csv", index=False)
print(tb.round(3)); print(chg.round(4), np.percentile(gaps, [2.5, 97.5]).round(4))
# head-to-head bet: pairs where Bend and pressure disagree
w = t = 0
for _, gg in J.groupby(["role", "period"]):
    for a, b in itertools.combinations(gg.itertuples(), 2):
        if (a.bend - b.bend) * (a.press - b.press) < 0:
            hb, lb = (a, b) if a.bend > b.bend else (b, a); t += 1; w += hb.press_f > lb.press_f
pd.DataFrame([dict(pairs=t, high_bend_wins=w, share=w / t)]).to_csv(f"{TAB}/f_bet.csv", index=False); print("bet", w, t, round(w / t, 3))

# ---------------- B value of +1 SD
EP_PRESS = d[d.pressure == 1].expected_points_added.mean() - d[d.pressure == 0].expected_points_added.mean()
SACK_PER_PRESS = d.sack.sum() / d.pressure.sum()
P = d.groupby("nfl_id").agg(n=("pressure", "size"), bend=("bend_idx", "mean"), press=("pressure", "mean"), proe=("proe", "mean"),
                            edge=("edge", "mean"), sacks=("sack", "sum")).reset_index()
P = P[P.n >= 100]; P["role"] = np.where(P.edge >= .5, "Edge", "Interior")
val = []
for r, s in P.groupby("role"):
    z = (s.bend - s.bend.mean()) / s.bend.std()
    m = smf.wls("press ~ z", s.assign(z=z), weights=s.n).fit()
    pp_ = m.params.z
    val.append(dict(role=r, players=len(s), bend_sd_player=s.bend.std(), pp_per_sd=100 * pp_, lo=100 * m.conf_int().loc["z", 0], hi=100 * m.conf_int().loc["z", 1],
                    median_press=100 * s.press.median(), p90_press=100 * s.press.quantile(.9), rel_lift=pp_ / s.press.median(),
                    extra_pressures_400=400 * pp_, extra_sacks_400=400 * pp_ * SACK_PER_PRESS, ep_400=400 * pp_ * -EP_PRESS,
                    elite_gap_pp=100 * (s.press.quantile(.9) - s.press.median()), elite_gap_in_sd=(s.press.quantile(.9) - s.press.median()) / pp_))
val = pd.DataFrame(val); val["ep_value_of_pressure"] = -EP_PRESS; val["sacks_per_pressure"] = SACK_PER_PRESS
val.to_csv(f"{TAB}/f_value_per_sd.csv", index=False); print(val.round(3).T)

# ---------------- C EPS
pp = pd.read_csv(f"{RAW_DIR}/player_play.csv", low_memory=False, usecols=["game_id", "play_id", "possession_team", "pass_result", "expected_points_added"])
gm = pd.read_csv(f"{RAW_DIR}/games.csv")
pl = pp.drop_duplicates(["game_id", "play_id"]).merge(gm[["game_id", "season", "season_type"]], on="game_id")
pl = pl[(pl.season_type == "REG") & pl.pass_result.notna()].copy(); pl["offense"] = pl.possession_team.replace({"LAR": "LA"})
gg = pl.groupby(["offense", "season", "game_id"]).expected_points_added.agg(["sum", "count"]).reset_index()
tt = gg.groupby(["offense", "season"])[["sum", "count"]].transform("sum")
gg["epa_base"] = (tt["sum"] - gg["sum"]) / (tt["count"] - gg["count"])
d = d.merge(gg[["offense", "season", "game_id", "epa_base"]], on=["offense", "season", "game_id"], how="left")
d["eps_play"] = -(d.expected_points_added - d.epa_base)
for v in ["bend_idx"]:
    d[v + "_z"] = (d[v] - d[v].mean()) / d[v].std(); d[v + "_b"] = d.groupby("nfl_id")[v + "_z"].transform("mean"); d[v + "_w"] = d[v + "_z"] - d[v + "_b"]
CT = "edge + C(down) + ytg + shotgun + score_diff_off + C(season)"
dd = d.dropna(subset=["eps_play"])
cl = {"groups": dd.nfl_id}
m1 = smf.ols(f"eps_play ~ bend_idx_w + bend_idx_b + {CT}", dd).fit(cov_type="cluster", cov_kwds=cl)
m2 = smf.ols(f"eps_play ~ pressure + {CT}", dd).fit(cov_type="cluster", cov_kwds=cl)
m3 = smf.ols(f"eps_play ~ bend_idx_w + bend_idx_b + pressure + {CT}", dd).fit(cov_type="cluster", cov_kwds=cl)
med = pd.DataFrame([dict(model="Bend only", term="bend_idx_w", coef=m1.params.bend_idx_w, lo=m1.conf_int().loc["bend_idx_w", 0], hi=m1.conf_int().loc["bend_idx_w", 1], p=m1.pvalues.bend_idx_w),
                    dict(model="Pressure only", term="pressure", coef=m2.params.pressure, lo=m2.conf_int().loc["pressure", 0], hi=m2.conf_int().loc["pressure", 1], p=m2.pvalues.pressure),
                    dict(model="Bend + pressure", term="bend_idx_w", coef=m3.params.bend_idx_w, lo=m3.conf_int().loc["bend_idx_w", 0], hi=m3.conf_int().loc["bend_idx_w", 1], p=m3.pvalues.bend_idx_w)])
med.to_csv(f"{TAB}/f_eps_mediation.csv", index=False); print(med.round(4))
E = dd.groupby("nfl_id").agg(n=("eps_play", "size"), eps_play=("eps_play", "mean"), proe=("proe", "mean"), bend=("bend_idx", "mean"),
                             edge=("edge", "mean")).reset_index()
E = E[E.n >= 100]; E["role"] = np.where(E.edge >= .5, "Edge", "Interior")
EPV = m2.params.pressure   # EP a pressure takes off the offense, controlling for situation
E["eps_press_per100"] = 100 * E.proe * EPV
E["eps_press_season400"] = 400 * E.proe * EPV
E["rushes"] = E.n
E = E.merge(names, on="nfl_id")
E["eps_value_of_pressure"] = EPV
E["bend_third"] = E.groupby("role").bend.transform(lambda x: rank_groups(x, 3, labels=["Low", "Mid", "High"]))
E = E.sort_values(["role", "eps_press_per100"], ascending=[True, False])
E.to_csv(f"{TAB}/f_eps_players.csv", index=False)
ec = [dict(role=r, rho_bend_epsplay=spearmanr(s.bend, s.eps_play).statistic, rho_bend_epspress=spearmanr(s.bend, s.eps_press_per100).statistic) for r, s in E.groupby("role")]
pd.DataFrame(ec).to_csv(f"{TAB}/f_eps_corr.csv", index=False); print(pd.DataFrame(ec).round(3))
print(E.groupby("role").head(6)[["display_name", "role", "bend", "eps_press_per100", "eps_press_season400", "eps_play"]].round(3))

# ---------------- D why Bend stabilises faster
rel = pd.read_csv(f"{TAB}/v_F_reliability.csv")
why = rel[rel.role != "All"].assign(noise_to_signal=lambda x: x.var_within / x.var_between,
                                    between_sd=lambda x: np.sqrt(x.var_between), within_sd=lambda x: np.sqrt(x.var_within))
why.to_csv(f"{TAB}/f_why_stabilise.csv", index=False); print(why[["metric", "role", "between_sd", "within_sd", "noise_to_signal", "rushes_for_r70"]].round(3))

# ---------------- E Combine measures
C = pd.read_csv(f"{TAB}/c_players.csv")
reps = pd.read_parquet(f"{TAB}/combine_reps.parquet")
labels = {"bend_signature": "Bend Signature", "hoop_g": "Hoop Bend G", "drill_burst": "Drill Burst",
          "ngs_athleticism_score": "NGS Athleticism Score", "broad_jump": "Broad jump", "vertical": "Vertical jump",
          "combine_weight": "Weight", "ten_yd_split": "10-yard split", "forty": "40-yard dash",
          "arm_length": "Arm length", "three_cone": "3-cone", "short_shuttle": "Short shuttle"}
rows = []
for v, lab in labels.items():
    s = C.dropna(subset=[v]); sign = -1 if v in ["ten_yd_split", "forty", "three_cone", "short_shuttle"] else 1
    rho = spearmanr(sign * s[v], s.proe).statistic
    bs = [spearmanr(sign * x[v], x.proe).statistic for x in (s.sample(len(s), replace=True, random_state=int(rng.integers(1e9))) for _ in range(2000))]
    rows.append(dict(metric=v, label=lab, n=len(s), rho=rho, lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5)))
cm = pd.DataFrame(rows).sort_values("rho", ascending=False); cm.to_csv(f"{TAB}/f_combine_measures.csv", index=False); print(cm.round(3))
h = reps[reps.drill_name == "RUN_THE_HOOP_DRILL"].groupby("nfl_id").size()
pos = reps[~reps.drill_name.isin(["FORTY_YARD_DASH", "SHORT_SHUTTLE", "THREE_CONE_DRILL"])].groupby("nfl_id").size()
pd.DataFrame([dict(hoop_reps_median=h.median(), hoop_players_2plus=(h >= 2).sum(), position_drill_reps_median=pos.median())]).to_csv(f"{TAB}/f_combine_reps.csv", index=False)

# ---------------- F regression candidates and year-over-year change
ps = d.groupby(["nfl_id", "season"]).agg(n=("pressure", "size"), press=("pressure", "mean"), bend=("bend_idx", "mean"),
                                          edge=("edge", "mean")).reset_index()
ps = ps[ps.n >= 50]; ps["role"] = np.where(ps.edge >= .5, "Edge", "Interior")
for (r, s_), gq in ps.groupby(["role", "season"]):
    b = np.polyfit(gq.bend, gq.press, 1, w=gq.n); ps.loc[gq.index, "bend_implied"] = np.polyval(b, gq.bend)
ps["gap"] = ps.press - ps.bend_implied
nx = ps.merge(ps, on="nfl_id", suffixes=("", "_next")); nx = nx[nx.season_next == nx.season + 1].copy()
nx["d_bend"] = nx.bend_next - nx.bend; nx["d_press"] = nx.press_next - nx.press
nx["d_bend_z"] = nx.groupby("role").d_bend.transform(lambda x: x / x.std())
mc = smf.wls("d_press ~ d_bend_z + role", nx, weights=np.minimum(nx.n, nx.n_next)).fit()
rr = np.corrcoef(nx.d_bend, nx.d_press)[0, 1]
nx["group"] = np.where(nx.gap < 0, "Pressure below his Bend", "Pressure above his Bend")
grp = nx.groupby("group").agg(players=("nfl_id", "size"), press_now=("press", "mean"), press_next=("press_next", "mean")).reset_index()
grp["change"] = grp.press_next - grp.press_now
grp["r_dbend_dpress"] = rr; grp["pp_per_sd_dbend"] = 100 * mc.params.d_bend_z
grp["pp_lo"], grp["pp_hi"] = 100 * mc.conf_int().loc["d_bend_z", 0], 100 * mc.conf_int().loc["d_bend_z", 1]
grp.to_csv(f"{TAB}/f_regression_candidates.csv", index=False)
nx.merge(names, on="nfl_id").sort_values("gap").to_csv(f"{TAB}/f_regression_pairs.csv", index=False)
print(grp.round(3).to_string()); print("r(dBend, dPressure) =", round(rr, 2), "pairs", len(nx))
