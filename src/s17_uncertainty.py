"""Step 17. Uncertainty for the round-8 charts, and does Burst add to Bend?

 1. Bootstrap 95% ranges (players resampled within role) for: share of each career-Bend third who became top-third pressure
    rushers (career Bend Index thirds, supplementary) and NFL pressure by Bend Signature third (Figure 3), plus a one-number trend test (Spearman, p-value).
 2. Draft boards, edge and interior together (Figure 9 is edge only; its test is in step 18): how often would a RANDOM order of the class match NFL pressure as well as the Bend Signature board?
    (permutation test per class and pooled over the three classes), and a bootstrap range for the gain over draft order.
 3. Burst: at the player level, does career Burst add to career Bend in explaining pressure? At the NFL Combine, which half of
    Bend Signature carries the signal (Drill Burst vs Hoop Bend G)?
Writes t_r9_*.csv
"""
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import spearmanr
from common import TAB, rank_groups, top_third

rng = np.random.default_rng(2027)
B = 4000
P = pd.read_csv(f"{TAB}/r_rankings.csv")
C = pd.read_csv(f"{TAB}/c_players.csv")
ROLES = ["Edge", "Interior"]


def thirds(s):
    return rank_groups(s, 3, labels=["Low", "Mid", "High"])


# ---------- 1a. supplementary: career Bend thirds -> share top-third pressure, bootstrap
rows = []
for role in ROLES:
    s = P[P.role == role].reset_index(drop=True)
    def stat(d):
        t = thirds(d.bend); top = top_third(d.press)
        return [top[t == k].mean() for k in ["Low", "Mid", "High"]]
    est = stat(s)
    bs = np.array([stat(s.sample(len(s), replace=True, random_state=int(rng.integers(1e9))).reset_index(drop=True)) for _ in range(B)])
    rho = spearmanr(s.bend, s.press)
    for k, lab in enumerate(["Low", "Mid", "High"]):
        rows.append(dict(figure="career_bend_index_thirds", role=role, third=lab, value=est[k], lo=np.nanpercentile(bs[:, k], 2.5),
                         hi=np.nanpercentile(bs[:, k], 97.5), players=len(s), rho_trend=rho.statistic, p_trend=rho.pvalue,
                         p_high_gt_low=np.mean(bs[:, 2] <= bs[:, 0])))

# ---------- 1b. Figure 3: Bend Signature thirds -> NFL pressure, bootstrap
for role in ROLES:
    s = C[(C.role == role)].dropna(subset=["bend_signature"]).reset_index(drop=True)
    def stat(d):
        t = thirds(d.bend_signature)
        return [d.press[t == k].mean() for k in ["Low", "Mid", "High"]]
    est = stat(s)
    bs = np.array([stat(s.sample(len(s), replace=True, random_state=int(rng.integers(1e9))).reset_index(drop=True)) for _ in range(B)])
    rho = spearmanr(s.bend_signature, s.press)
    for k, lab in enumerate(["Low", "Mid", "High"]):
        rows.append(dict(figure="fig3_combine_to_pressure", role=role, third=lab, value=est[k], lo=np.nanpercentile(bs[:, k], 2.5),
                         hi=np.nanpercentile(bs[:, k], 97.5), players=len(s), rho_trend=rho.statistic, p_trend=rho.pvalue,
                         p_high_gt_low=np.mean(bs[:, 2] <= bs[:, 0])))
U = pd.DataFrame(rows); U.to_csv(f"{TAB}/t_r9_thirds_uncertainty.csv", index=False)
print(U.round(3).to_string(index=False))

# ---------- 2. Boards: permutation test and bootstrap gain
rows, perm_all, obs_all, draft_all = [], [], [], []
for yr in [2023, 2024, 2025]:
    s = C[C.draft_year == yr].reset_index(drop=True)
    r_bs = spearmanr(s.bend_signature, s.proe).statistic; r_dr = spearmanr(-s.pick, s.proe).statistic
    perm = np.array([spearmanr(rng.permutation(s.bend_signature.values), s.proe).statistic for _ in range(B)])
    gain = []
    for _ in range(B):
        d = s.sample(len(s), replace=True, random_state=int(rng.integers(1e9)))
        gain.append(spearmanr(d.bend_signature, d.proe).statistic - spearmanr(-d.pick, d.proe).statistic)
    gain = np.array(gain)
    rows.append(dict(draft_year=yr, players=len(s), rho_draft=r_dr, rho_bs=r_bs, p_random_ge_bs=np.mean(perm >= r_bs),
                     p_random_ge_draft=np.mean(perm >= r_dr), gain=r_bs - r_dr, gain_lo=np.nanpercentile(gain, 2.5),
                     gain_hi=np.nanpercentile(gain, 97.5), share_boot_bs_ahead=np.nanmean(gain > 0)))
    perm_all.append(perm); obs_all.append(r_bs); draft_all.append(r_dr)
pm = np.mean(perm_all, axis=0)
rows.append(dict(draft_year="pooled (mean of 3)", players=len(C), rho_draft=np.mean(draft_all), rho_bs=np.mean(obs_all),
                 p_random_ge_bs=np.mean(pm >= np.mean(obs_all)), p_random_ge_draft=np.mean(pm >= np.mean(draft_all))))
Bd = pd.DataFrame(rows); Bd.to_csv(f"{TAB}/t_r9_boards_tests.csv", index=False)
print(Bd.round(3).to_string(index=False))

# ---------- 3a. Does career Burst add to career Bend? (player level, per role)
rows = []
for role in ROLES:
    s = P[P.role == role].copy()
    for v in ["bend", "burst", "press"]: s[v + "_z"] = (s[v] - s[v].mean()) / s[v].std()
    for f in ["press_z ~ bend_z", "press_z ~ burst_z", "press_z ~ bend_z + burst_z"]:
        m = smf.wls(f, s, weights=s.rushes).fit(cov_type="HC1")
        rows.append(dict(level="NFL career", role=role, model=f, r2=m.rsquared, b_bend=m.params.get("bend_z"), p_bend=m.pvalues.get("bend_z"),
                         b_burst=m.params.get("burst_z"), p_burst=m.pvalues.get("burst_z"), n=len(s)))
# ---------- 3b. NFL Combine: which half of Bend Signature carries the signal?
for role in ROLES:
    s = C[C.role == role].dropna(subset=["drill_burst", "hoop_g"]).copy()
    for v in ["drill_burst", "hoop_g", "bend_signature", "proe"]: s[v + "_z"] = (s[v] - s[v].mean()) / s[v].std()
    for f in ["proe_z ~ drill_burst_z", "proe_z ~ hoop_g_z", "proe_z ~ drill_burst_z + hoop_g_z", "proe_z ~ bend_signature_z"]:
        m = smf.ols(f, s).fit(cov_type="HC1")
        rows.append(dict(level="NFL Combine", role=role, model=f, r2=m.rsquared, b_bend=m.params.get("hoop_g_z", m.params.get("bend_signature_z")),
                         p_bend=m.pvalues.get("hoop_g_z", m.pvalues.get("bend_signature_z")), b_burst=m.params.get("drill_burst_z"),
                         p_burst=m.pvalues.get("drill_burst_z"), n=len(s)))
Bu = pd.DataFrame(rows); Bu.to_csv(f"{TAB}/t_r9_burst.csv", index=False)
print(Bu.round(3).to_string(index=False))
