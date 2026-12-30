"""Step 9. The two write-up tables as markdown (outputs/tables/writeup_tables.md).
 Table 1  The GM's board: Top / Middle / Bottom tiers by Bend Index (250+ rushes), with pressure and EPS
 Table 2  Evidence summary: every test, its estimate and 95% CI
"""
import numpy as np, pandas as pd
from common import TAB, rank_groups

P = pd.read_csv(f"{TAB}/r_rankings.csv"); P = P[P.rushes >= 250].copy()
eps = pd.read_csv(f"{TAB}/f_eps_players.csv")[["nfl_id", "eps_press_season400"]]
P = P.merge(eps, on="nfl_id", how="left")
# The GM's board: thirds of career Bend Index within edge / interior (250+ rushes) -> Top / Middle / Bottom
P["tier"] = P.groupby("role").bend.transform(lambda s: rank_groups(s, 3, labels=["Bottom", "Middle", "Top"]))
# EPS unit: one season = 300 rushes (17 games x ~18 rushes a game, the median for our 250+ rush players)
P["eps_season"] = P.eps_press_season400 * 300 / 400
P.to_csv(f"{TAB}/r_gm_tiers.csv", index=False)
# "Who becomes who": 2021 league rushers (BDB 2023 data) whose Bend percentile falls in the same range as the tier
import os
V = pd.read_csv(f"{TAB}/e_players_2021.csv") if os.path.exists(f"{TAB}/e_players_2021.csv") else None
if V is not None:   # the same Bend-thirds rule applied to the 2021 league (91 edge / 92 interior rushers)
    V["tier"] = V.groupby("role").bend.transform(lambda s: rank_groups(s, 3, labels=["Bottom", "Middle", "Top"]))
out = ["## Table 1. The GM's tiers: 2023-2025 pass rushers by Bend Index (250+ rushes)\n",
       "| Tier | Our players, best Bend first | Pressure % | EPS per season | Same tier, whole league 2021: pressure % (top names) |",
       "|---|---|---|---|---|"]
for role in ["Edge", "Interior"]:
    for t in ["Top", "Middle", "Bottom"]:
        g = P[(P.role == role) & (P.tier == t)].sort_values("bend", ascending=False)
        comp = ""
        if V is not None:
            v = V[(V.role == role) & (V.tier == t)].sort_values("press", ascending=False)
            comp = f"{100 * v.press.mean():.1f} ({', '.join(v.displayName.head(3))})"
        out.append(f"| **{role} {t}** | {', '.join(g.display_name)} | {100 * g.press.mean():.1f} | {g.eps_season.mean():+.1f} | {comp} |")
out.append("\nEPS = expected points subtracted: (pressures - expected pressures) x 0.56 expected points per pressure. "
           "Positive = points the rusher took off the offense beyond what an average rusher in the same situations would; "
           "negative = fewer. One season = 300 rushes.")
out.append("")
hy = pd.read_csv(f"{TAB}/v_B_hybrid.csv"); cv = pd.read_csv(f"{TAB}/v_G_cv.csv"); rel = pd.read_csv(f"{TAB}/v_F_reliability.csv")
lift = pd.read_csv(f"{TAB}/o_lift_by_tier.csv").set_index("tier"); oi = pd.read_csv(f"{TAB}/o_interaction.csv").set_index("term")
bo = pd.read_csv(f"{TAB}/o_bend_vs_opp.csv"); lm = pd.read_csv(f"{TAB}/c_link_models.csv"); rc = pd.read_csv(f"{TAB}/r_rank_corr.csv")
h = lambda m, t: hy[(hy.model == m) & (hy.term == t)].iloc[0]
f = lambda r: f"+{r.pp_per_sd:.1f} pp [{r.pp_lo:.1f}, {r.pp_hi:.1f}]"
rows = [
    ("Same player: +1 SD Bend on a rush (controls incl. Burst)", f(h("Bend + Burst", "bend_idx_w"))),
    ("Same player: +1 SD Burst on a rush (controls incl. Bend)", f(h("Bend + Burst", "burst_w"))),
    ("Bend measured only before pressure / throw", f(h("Bend measured before pressure/throw", "bend_idx_pp_w"))),
    ("Outcome = pressure after 2.0 s only", f(h("Pressure after 2.0 s only", "bend_idx_w"))),
    ("Edge only / interior only", f"{f(h('Bend + Burst (Edge)', 'bend_idx_w'))} / {f(h('Bend + Burst (Interior)', 'bend_idx_w'))}"),
    ("Cross-validated AUC (grouped by player): situation -> + Burst + Bend",
     f"{cv.auc.iloc[0]:.3f} -> {cv.auc.iloc[-1]:.3f} [{cv.auc_lo.iloc[-1]:.3f}, {cv.auc_hi.iloc[-1]:.3f}]"),
    ("Rushes to 70% reliable: Bend / Burst / pressure (edge)",
     " / ".join(f"{rel[(rel.metric == m) & (rel.role == 'Edge')].rushes_for_r70.iloc[0]:.0f}" for m in ["bend_idx", "burst", "pressure"])),
    ("+1 SD Bend, relative pressure lift vs Strong / Average / Weak OL",
     " / ".join(f"+{100 * lift.loc[t, 'rel']:.0f}%" for t in ["Strong", "Average", "Weak"]) + f" (interaction p = {oi.loc['bend_idx_w:opp_z', 'p']:.2f})"),
    ("Does a player's Bend drop vs better protection? (per SD)", f"{bo.coef.iloc[0]:+.2f} [{bo.lo.iloc[0]:.2f}, {bo.hi.iloc[0]:.2f}] Bend units"),
    ("Player Bend vs adjusted pressure, Spearman (edge / interior)",
     " / ".join(f"{rc[(rc.role == r) & (rc.metric == 'bend') & (rc.outcome == 'adj_press')].spearman.iloc[0]:.2f}" for r in ["Edge", "Interior"])),
]
m = lm[(lm.outcome == "nfl_proe_z") & (lm.model == "Draft slot + Bend Signature")].iloc[0]
d0 = lm[(lm.outcome == "nfl_proe_z") & (lm.model == "Draft slot only")].iloc[0]
rows.append(("Bend Signature -> NFL adj. pressure, holding draft slot (SD per SD)", f"+{m.cbs_beta:.2f} [{m.cbs_lo:.2f}, {m.cbs_hi:.2f}]; LOO R² {d0.loo_r2:.2f} -> {m.loo_r2:.2f}"))
out.append("## Table 2. Evidence summary (estimate [95% CI])\n")
out.append("| Test | Result |"); out.append("|---|---|")
out += [f"| {a} | {b} |" for a, b in rows]
open(f"{TAB}/writeup_tables.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
