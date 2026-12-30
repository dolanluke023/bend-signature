"""Step 4. Does the Bend Index (and Burst) cause-and-effect-plausibly drive pressure? Rigor checks.

 A  Spread: mean, SD, 10th/90th percentile and range of every rush metric, by alignment.
 B  Within/between-player logistic model (Mundlak / "hybrid" model): each metric is split into the
    player's own average (between) and the deviation of this rush from it (within). The WITHIN term asks
    "on the same player's rushes, does more bend mean more pressure?" so talent cannot explain it.
    Controls: alignment, down, distance, shotgun, score, season, opponent protection. SEs clustered by player.
 C  Timing: bend measured only before pressure/throw; pressure that arrives after 2.0 s only.
 D  Direction: inside (toward the QB) vs outside bends.
 E  Dose-response: pressure probability across the whole Bend Index range (spline), 95% band from a
    player-cluster bootstrap.
 F  Reliability: how many rushes until a player's average is 70% signal (variance components).
 G  Prediction: grouped (by player) 5-fold cross-validated AUC / Brier for nested models.
 H  Year-to-year: this season's Bend Index vs this season's pressure rate as a predictor of NEXT season's
    pressure rate (bootstrap CI of the difference).
Outputs: outputs/tables/v_*.csv
"""
import numpy as np, pandas as pd, statsmodels.api as sm, statsmodels.formula.api as smf
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss
from patsy import dmatrix
from common import TAB, rank_groups

rng = np.random.default_rng(2027)
d = pd.read_parquet(f"{TAB}/rushes.parquet")
d["role"] = np.where(d.edge == 1, "Edge", "Interior")
d["opp_z"] = (d.opp_pfr - d.opp_pfr.mean()) / d.opp_pfr.std()
CTRL = "edge + C(down) + ytg + shotgun + score_diff_off + C(season) + opp_z"

# ---------------- A spread
rows = []
for a, g in list(d.groupby("role")) + [("All", d)]:
    for v in ["burst", "bend_g", "bend_v", "bend_idx", "bend_t"]:
        s = g[v]
        rows.append(dict(role=a, metric=v, n=len(s), mean=s.mean(), sd=s.std(), p10=s.quantile(.1), p50=s.median(),
                         p90=s.quantile(.9), min=s.min(), max=s.max()))
pd.DataFrame(rows).round(3).to_csv(f"{TAB}/v_A_spread.csv", index=False)

# ---------------- B hybrid model
for v in ["bend_idx", "burst", "bend_idx_pp"]:
    d[v + "_z"] = (d[v] - d[v].mean()) / d[v].std()
    d[v + "_b"] = d.groupby("nfl_id")[v + "_z"].transform("mean")
    d[v + "_w"] = d[v + "_z"] - d[v + "_b"]


def hybrid(y, terms, data=d, name=""):
    ctrl = CTRL if data.edge.nunique() > 1 else CTRL.replace("edge + ", "")
    f = f"{y} ~ {terms} + {ctrl}"
    m = smf.logit(f, data).fit(disp=0, cov_type="cluster", cov_kwds={"groups": data.nfl_id.astype("category").cat.codes})
    me = m.get_margeff(at="overall").summary_frame()
    out = []
    for t in [x.strip() for x in terms.split("+")]:
        out.append(dict(model=name, outcome=y, term=t, odds_ratio=np.exp(m.params[t]),
                        or_lo=np.exp(m.conf_int().loc[t, 0]), or_hi=np.exp(m.conf_int().loc[t, 1]),
                        pp_per_sd=100 * me.loc[t, "dy/dx"], pp_lo=100 * me.loc[t, "Conf. Int. Low"],
                        pp_hi=100 * me.loc[t, "Cont. Int. Hi."], p=m.pvalues[t], n=int(m.nobs)))
    return out


res = []
res += hybrid("pressure", "bend_idx_w + bend_idx_b", name="Bend only")
res += hybrid("pressure", "burst_w + burst_b", name="Burst only")
res += hybrid("pressure", "bend_idx_w + bend_idx_b + burst_w + burst_b", name="Bend + Burst")
# C timing
res += hybrid("pressure", "bend_idx_pp_w + bend_idx_pp_b", name="Bend measured before pressure/throw")
late = d[d.early_pressure == 0]
res += hybrid("late_pressure", "bend_idx_w + bend_idx_b", data=late, name="Pressure after 2.0 s only")
for a in ["Edge", "Interior"]:
    s = d[d.role == a]
    res += hybrid("pressure", "bend_idx_w + bend_idx_b + burst_w + burst_b", data=s, name=f"Bend + Burst ({a})")
# interaction of within-player bend and burst
m = smf.logit(f"pressure ~ bend_idx_w * burst_w + bend_idx_b + burst_b + {CTRL}", d).fit(
    disp=0, cov_type="cluster", cov_kwds={"groups": d.nfl_id.astype("category").cat.codes})
res.append(dict(model="Bend x Burst interaction", outcome="pressure", term="bend_idx_w:burst_w",
                odds_ratio=np.exp(m.params["bend_idx_w:burst_w"]), p=m.pvalues["bend_idx_w:burst_w"], n=int(m.nobs)))
pd.DataFrame(res).to_csv(f"{TAB}/v_B_hybrid.csv", index=False)
print(pd.DataFrame(res)[["model", "term", "odds_ratio", "pp_per_sd", "pp_lo", "pp_hi", "p"]].round(4).to_string())

# ---------------- D direction (edge rushers): inside vs outside held turns
e = d[d.edge == 1].copy()
e["bend_q"] = rank_groups(e.bend_idx, 5, labels=[1, 2, 3, 4, 5])
dirtab = e.groupby(["bend_q", "bend_in"], observed=True).agg(rushes=("pressure", "size"), press=("pressure", "mean")).reset_index()
dirtab.to_csv(f"{TAB}/v_D_direction.csv", index=False)
md = smf.logit(f"pressure ~ bend_idx_w * bend_in + bend_idx_b + {CTRL.replace('edge + ', '')}", e).fit(
    disp=0, cov_type="cluster", cov_kwds={"groups": e.nfl_id.astype("category").cat.codes})
print("inside share (edge):", round(e.bend_in.mean(), 3), "| inside x bend p =", round(md.pvalues["bend_idx_w:bend_in"], 4),
      "OR", round(np.exp(md.params["bend_idx_w:bend_in"]), 3))
print(dirtab.pivot(index="bend_q", columns="bend_in", values="press").round(3))

# ---------------- E dose-response (spline) with player-cluster bootstrap
grid = np.linspace(0, d.bend_idx.quantile(.99), 60)
# marginal (standardised) curve: set every rush of the role to the same Bend Index, keep its real context, average
ref_rows = {a: s.sample(min(2000, len(s)), random_state=1) for a, s in d.groupby("role")}


def curve(data):
    out = {}
    for a, s in data.groupby("role"):
        f = "pressure ~ cr(bend_idx, df=4) + C(down) + ytg + shotgun + score_diff_off + C(season) + opp_z"
        mm = smf.logit(f, s).fit(disp=0)
        R = ref_rows[a]
        g = np.clip(grid, s.bend_idx.min(), s.bend_idx.max())
        big = pd.concat([R.assign(bend_idx=x) for x in g], ignore_index=True)
        out[a] = mm.predict(big).values.reshape(len(g), len(R)).mean(1)
    return out


base = curve(d)
ids = d.nfl_id.unique()
groups = {k: v for k, v in d.groupby("nfl_id")}
boots = {a: [] for a in base}
for b in range(200):
    samp = pd.concat([groups[i] for i in rng.choice(ids, len(ids))], ignore_index=True)
    try:
        c = curve(samp)
        for a in base: boots[a].append(c[a])
    except Exception:
        pass
rows = []
for a in base:
    B = np.array(boots[a])
    for i, x in enumerate(grid):
        rows.append(dict(role=a, bend_idx=x, press=base[a][i], lo=np.percentile(B[:, i], 2.5), hi=np.percentile(B[:, i], 97.5)))
pd.DataFrame(rows).to_csv(f"{TAB}/v_E_dose_response.csv", index=False)
# observed decile points for the figure
d["bend_dec"] = d.groupby("role").bend_idx.transform(lambda s: rank_groups(s, 10).astype(int))
d.groupby(["role", "bend_dec"]).agg(bend_idx=("bend_idx", "mean"), press=("pressure", "mean"), n=("pressure", "size")) \
    .reset_index().to_csv(f"{TAB}/v_E_deciles.csv", index=False)

# ---------------- F reliability via variance components (one-way random effects, method of moments)
rel = []
for v in ["bend_idx", "burst", "pressure"]:
    for a, s in list(d.groupby("role")) + [("All", d)]:
        gm = s.groupby("nfl_id")[v]
        n_i = gm.size(); k = len(n_i); N = n_i.sum()
        n0 = (N - (n_i ** 2).sum() / N) / (k - 1)
        msb = (n_i * (gm.mean() - s[v].mean()) ** 2).sum() / (k - 1)
        msw = ((s[v] - gm.transform("mean")) ** 2).sum() / (N - k)
        vb = max((msb - msw) / n0, 1e-12)
        n70 = 0.7 / 0.3 * msw / vb
        rel.append(dict(metric=v, role=a, players=k, var_between=vb, var_within=msw, icc=vb / (vb + msw),
                        rushes_for_r70=n70, r_at_100=100 * vb / (100 * vb + msw), r_at_250=250 * vb / (250 * vb + msw)))
rel = pd.DataFrame(rel)
rel.round(4).to_csv(f"{TAB}/v_F_reliability.csv", index=False)
print(rel[["metric", "role", "icc", "rushes_for_r70", "r_at_100"]].round(3).to_string())

# ---------------- G grouped cross-validated prediction
feats = {
    "Situation + opponent": [],
    "+ Burst": ["burst_z"],
    "+ Bend Index": ["bend_idx_z"],
    "+ Burst + Bend Index": ["burst_z", "bend_idx_z"],
}
X0 = pd.get_dummies(d[["edge", "down", "ytg", "shotgun", "score_diff_off", "season", "opp_z"]].astype(float)
                    .assign(down=d.down.astype(str), season=d.season.astype(str)), drop_first=True).astype(float)
y = d.pressure.values; grp = d.nfl_id.values
cv = []
for name, fs in feats.items():
    X = pd.concat([X0, d[fs]], axis=1).values if fs else X0.values
    p = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, grp):
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        lr = LogisticRegression(max_iter=2000).fit((X[tr] - mu) / sd, y[tr])
        p[te] = lr.predict_proba((X[te] - mu) / sd)[:, 1]
    # bootstrap CI of AUC by player
    aucs = []
    for b in range(200):
        pick = rng.choice(np.unique(grp), len(np.unique(grp)))
        ix = np.concatenate([np.nonzero(grp == i)[0] for i in pick])
        aucs.append(roc_auc_score(y[ix], p[ix]))
    cv.append(dict(model=name, auc=roc_auc_score(y, p), auc_lo=np.percentile(aucs, 2.5), auc_hi=np.percentile(aucs, 97.5),
                   brier=brier_score_loss(y, p), logloss=log_loss(y, p)))
cv = pd.DataFrame(cv); cv.to_csv(f"{TAB}/v_G_cv.csv", index=False); print(cv.round(4))

# ---------------- H year-to-year
ps = d.groupby(["nfl_id", "season"]).agg(n=("pressure", "size"), press=("pressure", "mean"), bend=("bend_idx", "mean"),
                                          burst=("burst", "mean"), edge=("edge", "mean")).reset_index()
ps = ps[ps.n >= 100]
nx = ps.merge(ps.assign(season=ps.season - 1), on=["nfl_id", "season"], suffixes=("", "_next"))
nx["role"] = np.where(nx.edge >= .5, "Edge", "Interior")
# within alignment z so edge/interior mix does not create the correlation
for c in ["press", "bend", "burst", "press_next"]:
    nx[c + "_za"] = nx.groupby("role")[c].transform(lambda s: (s - s.mean()) / s.std())
out = []
for lab, x in [("Bend Index", "bend_za"), ("Pressure rate", "press_za"), ("Burst", "burst_za")]:
    r = np.corrcoef(nx[x], nx.press_next_za)[0, 1]
    bs = []
    for b in range(2000):
        s = nx.sample(len(nx), replace=True, random_state=int(rng.integers(1e9)))
        bs.append(np.corrcoef(s[x], s.press_next_za)[0, 1] - np.corrcoef(s.press_za, s.press_next_za)[0, 1])
    out.append(dict(predictor=lab, r_next_press=r, diff_vs_press=np.mean(bs), diff_lo=np.percentile(bs, 2.5),
                    diff_hi=np.percentile(bs, 97.5), pairs=len(nx)))
nx.to_csv(f"{TAB}/v_H_pairs.csv", index=False)
out = pd.DataFrame(out); out.to_csv(f"{TAB}/v_H_year_to_year.csv", index=False); print(out.round(3))
