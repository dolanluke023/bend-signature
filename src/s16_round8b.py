"""Step 16. Main figures: one simple story per chart, edge and interior in separate panels. Every chart names the metric it uses.

 fig3_combine_to_pressure  NFL Combine: Drill Burst alone, Hoop Bend G alone, Bend Signature -> NFL pressure rate, by thirds
 fig4_games_to_pressure    Every player ranked by in-game Bend Signature vs his NFL pressure rate; top third of the position = elite
 fig6_the_decision         Players in NFL Combine Bend Signature thirds: share who became top-third pressure rushers, with counts
 fig7_evaluate_early       Rushes needed before in-game Bend Signature and pressure rate are 70% reliable (figS12: the 50-rush rank match)
 fig8_every_line           Players with an elite NFL Combine Bend Signature vs everyone else, against the best, average and worst lines
 fig9_edge_boards          Edge rushers by class: draft order, Drill Burst, Hoop Bend G, Bend Signature; bars = NFL pressure rate
Tables: t_round8b_*.csv
"""
import numpy as np, pandas as pd, matplotlib, matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from common import TAB, FIG, cut_point, in_game_bend_signature, rank_groups, top_third, zscore

EDGE, INT, GRAYD, GRAYL = "#257de0", "#f47230", "#7a7a7a", "#c9c9c9"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
ROLE_C = {"Edge": EDGE, "Interior": INT}
RAMP = {"Edge": ["#bcd8f7", "#7fb3ef", EDGE], "Interior": ["#fbd2b8", "#f8a676", INT]}   # light -> dark = low -> high Bend
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11.5, "axes.edgecolor": "#bdbdbd", "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "savefig.dpi": 200, "savefig.bbox": "tight", "axes.titleweight": "bold", "axes.titlesize": 14,
                     "axes.titlelocation": "left"})
ROLES = ["Edge", "Interior"]


def title(fig, t, s=None):
    """Headline + subtitle placed in points above the highest axes title."""
    from matplotlib.transforms import offset_copy
    fig.canvas.draw(); rd = fig.canvas.get_renderer()
    top = max([a.get_position().y1 for a in fig.axes] + [fig.transFigure.inverted().transform((0, a._left_title.get_window_extent(rd).y1))[1]
                                                          for a in fig.axes if a.get_title(loc="left") or a.get_title(loc="center")])
    fig.text(0.01, top, t, ha="left", va="bottom", fontsize=17, fontweight="bold", color=INK,
             transform=offset_copy(fig.transFigure, fig=fig, y=(24 + 15 * s.count("\n") + 16) if s else 16, units="points"))
    if s: fig.text(0.01, top, s, ha="left", va="bottom", fontsize=11.5, color=INK2,
                   transform=offset_copy(fig.transFigure, fig=fig, y=18, units="points"))


def save(fig, name):
    fig.savefig(f"{FIG}/{name}.png", facecolor="white"); plt.close(fig); print("saved", name)


def bars(a, labels, vals, role, ymax, fmt="{:.0f}%", label_all=True, inside=False):
    cols = RAMP[role] if len(vals) == 3 else [RAMP[role][0]] * (len(vals) - 1) + [RAMP[role][2]]
    a.bar(range(len(vals)), vals, color=cols, width=0.68)
    for i, v in enumerate(vals):
        if label_all or i in (0, len(vals) - 1):
            if inside: a.text(i, v / 2, fmt.format(v), ha="center", va="center", fontsize=14, fontweight="bold", color=INK)
            else: a.text(i, v + ymax * 0.015, fmt.format(v), ha="center", va="bottom", fontsize=14, fontweight="bold", color=INK)
    a.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True, nbins=5))
    a.set_xticks(range(len(vals))); a.set_xticklabels(labels); a.set_ylim(0, ymax); a.grid(axis="x", visible=False)


rx = pd.read_parquet(f"{TAB}/rushes_xp.parquet")
P = pd.read_csv(f"{TAB}/r_rankings.csv")
P["bend_third"] = P.groupby("role").bend.transform(lambda s: rank_groups(s, 3, labels=["Low", "Mid", "High"]))
P["press_top3"] = P.groupby("role").press.transform(lambda s: top_third(s))
out = {}

# ================= rush level: five Bend Index groups inside each role (numbers quoted in the text; table only)
rx["bgrp"] = rx.groupby("role").bend_idx.transform(lambda s: rank_groups(s, 5).astype(int))
G = rx.groupby(["role", "bgrp"]).agg(press=("pressure", "mean"), n=("pressure", "size")).reset_index()
G.to_csv(f"{TAB}/t_round8b_rush_groups.csv", index=False); out["rush_groups"] = G

# ================= fig4 player level: in-game Bend Signature (ranked inside the position) vs NFL pressure rate; top third = elite
P["game_bs"] = in_game_bend_signature(rx, P).values
P["game_third"] = P.groupby("role").game_bs.transform(lambda s: rank_groups(s, 3, labels=["Low", "Mid", "Elite"]))
P["game_order"] = P.groupby("role").game_bs.rank(method="first").astype(int)
GT = P.groupby(["role", "game_third"], observed=True).agg(players=("nfl_id", "size"), press=("press", "mean"), top3=("press_top3", "sum")).reset_index()
GT.to_csv(f"{TAB}/t_round11_game_thirds.csv", index=False); out["game_thirds"] = GT
NAMES = {"Edge": {"Chop Robinson": (4, 13, "right"), "Will Anderson": (-9, 0, "right"), "Jared Verse": (9, 2, "left"), "Byron Young": (9, 2, "left"),
                  "Jalyx Hunt": (-9, 0, "right"), "Jack Sawyer": (4, -13, "center")},
         "Interior": {"Braden Fiske": (-9, 0, "right"), "Gervon Dexter": (14, 13, "right")}}
# the same thirds on obvious passing downs (2nd and 10+, 3rd or 4th and 5+), players with 20+ such rushes (numbers quoted in the text; table only)
ob = rx[((rx.down == 2) & (rx.yards_to_go >= 10)) | ((rx.down >= 3) & (rx.yards_to_go >= 5))]
ob = P[["nfl_id", "role", "game_third", "game_bs"]].merge(ob.groupby("nfl_id").pressure.agg(press="mean", rushes="size").reset_index(), on="nfl_id"); ob = ob[ob.rushes >= 20]
OB = ob.groupby(["role", "game_third"], observed=True).agg(players=("nfl_id", "size"), press=("press", "mean")).reset_index()
OB["rho"] = OB.role.map({k: spearmanr(g.game_bs, g.press).statistic for k, g in ob.groupby("role")}); OB.to_csv(f"{TAB}/t_r13_passing_downs.csv", index=False); out["passing_downs"] = OB
fig, axs = plt.subplots(1, 2, figsize=(12.5, 6), sharey=True, gridspec_kw=dict(wspace=0.06))
for a, role in zip(axs, ROLES):
    s = P[P.role == role]; x = 0.5; g = GT[GT.role == role].set_index("game_third")
    for t, lab, al in [("Low", "Lowest third", 0.0), ("Mid", "Middle third", 0.0), ("Elite", "ELITE (top third)", 0.13)]:
        n = int(g.players[t]); v = 100 * g.press[t]
        a.axvspan(x, x + n, color=ROLE_C[role], alpha=al, lw=0); a.plot([x + 0.4, x + n - 0.4], [v, v], color=ROLE_C[role], lw=2.5, ls="--", alpha=0.9, zorder=2)
        a.text(x + n / 2, 22.6, lab, ha="center", va="center", fontsize=12, color=ROLE_C[role] if t == "Elite" else INK2, fontweight="bold")
        a.text(x + n / 2, 21.0, f"pressure {v:.1f}%", ha="center", va="center", fontsize=12, color=INK, fontweight="bold")
        x += n
        if t != "Elite": a.axvline(x, color=GRAYL, lw=1)
    a.scatter(s.game_order, 100 * s.press, s=75, color=[ROLE_C[role] if t == "Elite" else RAMP[role][1] for t in s.game_third], edgecolor=[INK if nm in NAMES[role] else "white" for nm in s.display_name], lw=1.3, zorder=3)
    for q in s[s.display_name.isin(NAMES[role])].itertuples():
        dx, dy, ha = NAMES[role][q.display_name]
        a.annotate(q.display_name, (q.game_order, 100 * q.press), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center", fontsize=10.5, color=INK, zorder=4)
    a.set_xlim(0.5, len(s) + 0.5); a.set_ylim(0, 24); a.set_xticks([]); a.set_yticks([0, 5, 10, 15, 20]); a.set_yticklabels(["0%", "5%", "10%", "15%", "20%"])
    a.set_title(f"{role} ({len(s)} players)", color=ROLE_C[role]); a.set_xlabel("In-game Bend Signature", fontsize=12)
axs[0].set_ylabel("NFL pressure rate, 2023-2025", fontsize=12)
title(fig, "Game day: the higher the in-game Bend Signature, the more pressure",
      "Each dot = one player with 100+ rushes, sorted left to right by his in-game Bend Signature (named players are outlined).\n"
      "Dashed line = the group's average pressure rate.")
save(fig, "fig4_games_to_pressure")

# ================= fig6 the decision: NFL Combine Bend Signature thirds -> share who became top pressure rushers (top third in NFL pressure rate at the position,
#                   among the players who have an NFL Combine Bend Signature)
C5 = pd.read_csv(f"{TAB}/c_players.csv").dropna(subset=["bend_signature"])
C5["third"] = C5.groupby("role").bend_signature.transform(lambda s: rank_groups(s, 3, labels=["Low", "Mid", "Elite"])); C5["top"] = C5.groupby("role").press.transform(lambda s: top_third(s))
rk5 = rx[rx.season == rx.nfl_id.map(C5.set_index("nfl_id").draft_year)].groupby("nfl_id").pressure.agg(["mean", "size"]); C5["rookie_press"] = C5.nfl_id.map(rk5["mean"][rk5["size"] >= 75])   # rookie season, 75+ rushes
T = C5.groupby(["role", "third"], observed=True).agg(players=("nfl_id", "size"), top3=("top", "mean"), press=("press", "mean"), rookies=("rookie_press", "count"), rookie_press=("rookie_press", "mean")).reset_index()
T.to_csv(f"{TAB}/t_round8b_player_thirds.csv", index=False); out["player_thirds"] = T
fig, axs = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True, gridspec_kw=dict(wspace=0.08))
for a, role in zip(axs, ROLES):
    s = T[T.role == role].set_index("third").loc[["Low", "Mid", "Elite"]]
    bars(a, ["Low", "Middle", "ELITE (top third)"], 100 * s.top3.values, role, 75)
    for i, r_ in enumerate(s.itertuples()): a.text(i, 1.6, f"{round(r_.top3 * r_.players)} of {r_.players}", ha="center", va="bottom", fontsize=11.5, color=INK) if r_.top3 > 0 else a.text(i, 6.5, f"0 of {r_.players}", ha="center", va="bottom", fontsize=11.5, color=INK)
    a.set_title(f"{role} ({int(s.players.sum())} players)", color=ROLE_C[role])
    a.set_xlabel("NFL Combine Bend Signature")
axs[0].set_ylabel("Players who became\ntop pressure rushers (%)")
title(fig, "Elite at the NFL Combine: 11 of 20 became top pressure rushers",
      "59 defensive linemen, split into thirds by NFL Combine Bend Signature. Each bar is a share of its own group.\n"
      "Top pressure rusher = top third in NFL pressure rate at his position, 2023-2025.")
save(fig, "fig6_the_decision")

# ================= rushes needed before a player's average is 70% reliable (same method as step 4 F; players with 100+ rushes; quoted in the text)
rel = []
for role in ROLES:
    d = rx[(rx.role == role) & rx.nfl_id.isin(P[P.role == role].nfl_id)].dropna(subset=["bend_g", "speed_1s"]).copy()
    sd = d.groupby("nfl_id")[["bend_g", "speed_1s"]].mean().std(); d["signature"] = (d.bend_g / sd.bend_g + d.speed_1s / sd.speed_1s) / 2   # one rush's share of in-game Bend Signature
    for v in ["signature", "pressure"]:
        gm = d.groupby("nfl_id")[v]; n_i = gm.size(); k, n = len(n_i), n_i.sum(); n0 = (n - (n_i ** 2).sum() / n) / (k - 1)
        msb = (n_i * (gm.mean() - d[v].mean()) ** 2).sum() / (k - 1); msw = ((d[v] - gm.transform("mean")) ** 2).sum() / (n - k)
        rel.append(dict(role=role, metric=v, players=k, rushes_for_r70=0.7 / 0.3 * msw / ((msb - msw) / n0)))
rel = pd.DataFrame(rel); rel.to_csv(f"{TAB}/t_r15_reliability.csv", index=False); out["reliability"] = rel

# ================= fig7 evaluate early: 50 random rushes vs all his other rushes (rank vs rank)
N, REPS = 50, 200
rng = np.random.default_rng(11)
rows, keep = [], {}
for role in ROLES:
    ids = P[(P.role == role) & (P.rushes >= 200)].nfl_id.values
    groups = [rx[(rx.nfl_id == i)][["bend_g", "speed_1s", "pressure"]].values for i in ids]
    reps = []
    for k in range(REPS):
        A, B = [], []
        for g in groups:
            idx = rng.permutation(len(g)); A.append(np.nanmean(g[idx[:N]], 0)); B.append(np.nanmean(g[idx[N:]], 0))
        A, B = (np.column_stack([(zscore(m[:, 0]) + zscore(m[:, 1])) / 2, m[:, 2]]) for m in (np.array(A), np.array(B)))   # in-game Bend Signature, pressure rate
        reps.append((spearmanr(A[:, 0], B[:, 0]).statistic, spearmanr(A[:, 1], B[:, 1]).statistic, A, B))
    rb, rp = np.mean([r[0] for r in reps]), np.nanmean([r[1] for r in reps])
    best = min(reps, key=lambda r: abs(r[0] - rb) + abs(r[1] - rp))
    keep[role] = (rb, rp, best, len(ids))
    rows.append(dict(role=role, players=len(ids), rushes_sampled=N, rho_bend=rb, rho_press=rp,
                     rho_bend_lo=np.percentile([r[0] for r in reps], 5), rho_press_lo=np.nanpercentile([r[1] for r in reps], 5)))
E = pd.DataFrame(rows); E.to_csv(f"{TAB}/t_round8b_evaluate_early.csv", index=False); out["evaluate_early"] = E
fig, axs = plt.subplots(2, 2, figsize=(10.5, 9.6), gridspec_kw=dict(wspace=0.3, hspace=0.3))
for i, role in enumerate(ROLES):
    rb, rp, best, n = keep[role]; A, B = best[2], best[3]
    for j, (col, nm, rr) in enumerate([(0, "In-game Bend Signature", rb), (1, "Pressure rate", rp)]):
        a = axs[i, j]; ra = pd.Series(A[:, col]).rank(pct=True) * 100; rb_ = pd.Series(B[:, col]).rank(pct=True) * 100
        a.plot([0, 100], [0, 100], color=GRAYL, lw=1.5, ls="--")
        a.scatter(ra, rb_, s=80, color=ROLE_C[role] if j == 0 else GRAYD, edgecolor="white", lw=1.5, zorder=3)
        a.set_xlim(0, 105); a.set_ylim(0, 105); a.set_aspect("equal")
        a.set_title(f"{role}: {nm}", color=ROLE_C[role] if j == 0 else INK2, fontsize=12)
        a.text(0.96, 0.05, f"match: {rr:.2f}", transform=a.transAxes, va="bottom", ha="right",
               fontsize=12.5, fontweight="bold", color=ROLE_C[role] if j == 0 else GRAYD)
        a.set_xticks([0, 50, 100]); a.set_yticks([0, 50, 100])
        if i == 1: a.set_xlabel(f"{nm}: rank from 50 rushes\n(about 3 games)")
        a.set_ylabel(f"{nm}:\nrank from all other rushes")
title(fig, "Bend Signature is reliable faster than pressure rate:\nafter three games, its ranking already holds up",
      "Each dot = one full-time rusher (200+ rushes). Dots on the dashed line = the small sample got his rank right.\n"
      "Match = rank correlation, averaged over 200 random draws (1 = perfect).")
save(fig, "figS12_rank_match")
# the main figure: how many rushes until the number can be trusted
fig, axs = plt.subplots(1, 2, figsize=(12, 3.9), sharex=True, gridspec_kw=dict(wspace=0.08))
for a, role in zip(axs, ROLES):
    v = rel[rel.role == role].set_index("metric").rushes_for_r70
    for y, (m, lab, col) in enumerate([("pressure", "Pressure rate", "#bdbdbd"), ("signature", "In-game\nBend Signature", ROLE_C[role])]):
        a.barh(y, v[m], color=col, height=0.62); a.text(v[m] + 6, y, f"{v[m]:.0f} rushes", va="center", ha="left", fontsize=15, fontweight="bold", color=INK)
    a.set_yticks([0, 1]); a.set_yticklabels(["Pressure rate", "In-game\nBend Signature"] if role == "Edge" else ["", ""], fontsize=13, color=INK); a.set_xlim(0, 470); a.grid(axis="y", visible=False)
    a.set_title(f"{role} ({int(rel[rel.role == role].players.iloc[0])} players)", color=ROLE_C[role]); a.set_xlabel("Rushes needed before the number is 70% reliable")
title(fig, "Bend Signature is reliable faster than pressure rate", "Shorter bar = you can trust the number sooner. A full-time edge rusher gets about 18 rushes a game.")
save(fig, "fig7_evaluate_early")
# with limited reps, which number is the better guide to a player's pressure rate on all his OTHER rushes? (200+ rushes; 400 random draws of 50; table only)
rows = []; rng7 = np.random.default_rng(3)
for role in ROLES:
    ids = P[(P.role == role) & (P.rushes >= 200)].nfl_id.values; G7 = [rx[rx.nfl_id == i][["bend_g", "speed_1s", "pressure"]].dropna().values for i in ids]; o = []
    for _ in range(400):
        A, B = [], []
        for m in G7: q = rng7.permutation(len(m)); A.append(m[q[:50]].mean(0)); B.append(m[q[50:], 2].mean())
        A = np.array(A); o.append((spearmanr(zscore(A[:, 0]) + zscore(A[:, 1]), B).statistic, spearmanr(A[:, 2], B).statistic))
    o = np.array(o); rows.append(dict(role=role, players=len(ids), rho_signature_to_later_pressure=o[:, 0].mean(), rho_pressure_to_later_pressure=o[:, 1].mean(), signature_better_share=(o[:, 0] > o[:, 1]).mean()))
# season to season: which number from one season is the better guide to pressure rate the next season? (75+ rushes in both; table only)
S7 = rx[rx.nfl_id.isin(P.nfl_id)].groupby(["nfl_id", "season"]).agg(n=("pressure", "size"), p=("pressure", "mean"), t=("bend_g", "mean"), s=("speed_1s", "mean")).reset_index(); S7 = S7[S7.n >= 75]
S7["role"] = S7.nfl_id.map(P.set_index("nfl_id").role); S7["bs"] = (S7.groupby("role").t.transform(zscore) + S7.groupby("role").s.transform(zscore)) / 2
N7 = S7.merge(S7[["nfl_id", "season", "p"]].assign(season=S7.season - 1), on=["nfl_id", "season"], suffixes=("", "_next"))
YY = pd.DataFrame([dict(role=k, pairs=len(g), rho_signature_to_next_pressure=spearmanr(g.bs, g.p_next).statistic, rho_pressure_to_next_pressure=spearmanr(g.p, g.p_next).statistic) for k, g in N7.groupby("role")])
YY.to_csv(f"{TAB}/t_r17_next_season.csv", index=False); out["next_season"] = YY
# how the two metrics relate: rank match between a player's in-game Bend Signature and his average in-game Bend Index (table only)
Q9 = P[["nfl_id", "role"]].copy(); Q9["bs"] = in_game_bend_signature(rx, Q9).values; Q9["bi"] = Q9.nfl_id.map(rx.groupby("nfl_id").bend_idx.mean())
RL = pd.DataFrame([dict(role=k, players=len(g), rho_signature_vs_index=spearmanr(g.bs, g.bi).statistic) for k, g in Q9.groupby("role")]); RL.to_csv(f"{TAB}/t_r18_two_metrics.csv", index=False); out["two_metrics"] = RL
LR = pd.DataFrame(rows); LR.to_csv(f"{TAB}/t_r16_limited_reps.csv", index=False); out["limited_reps"] = LR

# ================= career Bend thirds vs the best and worst lines (numbers quoted in the text; table only)
rx2 = rx.merge(P[["nfl_id", "bend_third"]], on="nfl_id", how="inner")
L = rx2.groupby(["role", "opp_tier", "bend_third"], observed=True).agg(press=("pressure", "mean"), rushes=("pressure", "size")).reset_index()
L["role_avg_all_lines"] = L.role.map(rx2.groupby("role").pressure.mean()); L.to_csv(f"{TAB}/t_round8b_best_lines.csv", index=False); out["best_lines"] = L

# ================= rushes in the top 20% of Bend Index vs all other rushes, by line (table only)
rx["top_bend"] = rx.bend_idx >= rx.groupby("role").bend_idx.transform(lambda s: cut_point(s, 4, 5))
EL = rx.groupby(["role", "opp_tier", "top_bend"], observed=True).agg(press=("pressure", "mean"), rushes=("pressure", "size")).reset_index()
EL.to_csv(f"{TAB}/t_round10_top_bend_by_line.csv", index=False); out["top_bend_by_line"] = EL

# ================= fig8 elite NFL Combine Bend Signature (top third) vs everyone else, by quality of the offensive line; player averages, as in fig3
C8 = pd.read_csv(f"{TAB}/c_players.csv").dropna(subset=["bend_signature"])
C8["elite"] = C8.groupby("role").bend_signature.transform(lambda s: rank_groups(s, 3).astype(int)) == 2
L8 = rx[["nfl_id", "opp_tier", "pressure"]].merge(C8[["nfl_id", "role", "elite"]], on="nfl_id").groupby(["role", "opp_tier", "elite", "nfl_id"], observed=True).pressure.agg(["mean", "size"]).reset_index()
EL = L8.groupby(["role", "opp_tier", "elite"], observed=True).agg(players=("nfl_id", "size"), press=("mean", "mean"), rushes=("size", "sum")).reset_index()
avg_all = C8.groupby("role").press.mean(); EL["role_avg_all_lines"] = EL.role.map(avg_all)
EL.to_csv(f"{TAB}/t_round11_elite_by_line.csv", index=False); out["elite_by_line"] = EL
fig, axs = plt.subplots(1, 2, figsize=(12, 5), sharey=True, gridspec_kw=dict(wspace=0.08))
for a, role in zip(axs, ROLES):
    for i, tier in enumerate(["Strong", "Average", "Weak"]):
        for k, (el, col) in enumerate([(False, "#cfcfcf"), (True, ROLE_C[role])]):
            v = 100 * EL[(EL.role == role) & (EL.opp_tier == tier) & (EL.elite == el)].press.iloc[0]
            a.bar(i + 0.4 * k - 0.2, v, width=0.37, color=col, label=("Elite Bend Signature (top third)" if el else "Everyone else") if i == 0 else None)
            a.text(i + 0.4 * k - 0.2, 0.45, f"{v:.1f}%", ha="center", va="bottom", fontsize=11, fontweight="bold", color="white" if el else INK)      # at the foot of the bar, clear of the average line
    a.set_xticks(range(3)); a.set_xticklabels(["Best lines", "Average lines", "Worst lines"], fontsize=12, color=INK); a.set_ylim(0, 20); a.set_yticks([0, 5, 10, 15, 20]); a.grid(axis="x", visible=False)
    av = 100 * P[P.role == role].press.mean(); a.axhline(av, color="black", lw=2.6, ls="--", zorder=4, label=f"Average {role.lower()} pressure rate: {av:.1f}%")      # average over every ranked player at the position (100+ rushes)
    h, l = a.get_legend_handles_labels(); o = [l.index("Everyone else"), l.index("Elite Bend Signature (top third)")] + [q for q, x in enumerate(l) if x.startswith("Average")]
    a.legend([h[i] for i in o], [l[i] for i in o], loc="upper left", frameon=False, fontsize=12, handlelength=2.6); a.set_title(role, color=ROLE_C[role])
axs[0].set_ylabel("NFL pressure rate (%)")
title(fig, "An elite Bend Signature wins against every kind of line, even the best",
      "Players grouped by NFL Combine Bend Signature. Lines split into thirds by the pressure rate they allow in a season (Pro Football Reference).")
save(fig, "fig8_every_line")

# ================= fig3 NFL Combine: each measurement alone, then Bend Signature -> NFL pressure rate
C = pd.read_csv(f"{TAB}/c_players.csv").dropna(subset=["bend_signature"])
MEAS = [("drill_burst", "Drill Burst alone\n(first step)"), ("hoop_g", "Hoop Bend G alone\n(the turn)"), ("bend_signature", "BEND SIGNATURE\n(the two together)")]
rows = []
for col, _l in MEAS:
    C["t3"] = C.groupby("role")[col].transform(lambda s: rank_groups(s, 3, labels=["Low", "Mid", "High"]))
    rows.append(C.groupby(["role", "t3"], observed=True).agg(players=("nfl_id", "size"), press=("press", "mean")).reset_index().assign(measure=col))
K3 = pd.concat(rows); K3.to_csv(f"{TAB}/t_round8b_combine_thirds.csv", index=False); out["combine_thirds"] = K3
fig, axs = plt.subplots(2, 3, figsize=(12, 8.2), sharey=True, gridspec_kw=dict(wspace=0.06, hspace=0.42))
for i, role in enumerate(ROLES):
    for j, (col, lab) in enumerate(MEAS):
        a = axs[i, j]; s = K3[(K3.role == role) & (K3.measure == col)].set_index("t3").loc[["Low", "Mid", "High"]]
        bars(a, ["Low", "Middle", "High" if j < 2 else "ELITE\n(top third)"], 100 * s.press.values, role, 15, fmt="{:.1f}%")
        if j < 2: [p.set_alpha(0.55) for p in a.patches]
        a.set_title(lab, fontsize=12.5, color=ROLE_C[role] if j == 2 else INK2)
        if i == 1: a.set_xlabel(["Players by Drill Burst", "Players by Hoop Bend G", "Players by Bend Signature"][j], fontsize=11.5)
    axs[i, 0].set_ylabel(f"{role.upper()} ({int(s.players.sum())} players)\nNFL pressure rate (%)", color=ROLE_C[role], fontweight="bold")
title(fig, "The higher the Bend Signature at the NFL Combine, the more NFL pressure",
      "59 defensive linemen, sorted by each NFL Combine score and split into thirds (about 10 players per bar).\n"
      "Bars = their average NFL pressure rate, 2023-2025.")
save(fig, "fig3_combine_to_pressure")

# ================= fig9 edge boards: four orderings of each class, bars = actual NFL pressure rate
c = pd.read_csv(f"{TAB}/c_players.csv"); c = c[(c.role == "Edge") & c.bend_signature.notna()]
short = lambda n: n.split()[0][0] + ". " + " ".join(n.split()[1:])
LISTS = [("pick", True, "Actual draft order"), ("drill_burst", False, "By Drill Burst"), ("hoop_g", False, "By Hoop Bend G"), ("bend_signature", False, "By BEND SIGNATURE")]
K, rows = 6, []
# Will Anderson (2023, pick 3) has the best NFL pressure rate in his class but did not run Run the Hoop, so he has no Hoop Bend G and no
# Bend Signature. He is shown on top of the 2023 lists with an asterisk, without a rank, and is left out of every correlation.
STAR = {2023: P[P.display_name == "Will Anderson"].iloc[0]}
fig, axs = plt.subplots(3, 4, figsize=(15, 11.2), gridspec_kw=dict(wspace=0.08, hspace=0.24))
for i, yr in enumerate([2023, 2024, 2025]):
    s = c[c.draft_year == yr].copy(); best = s.press.idxmax(); rec = dict(draft_year=yr, players=len(s))
    for j, (col, asc, lab) in enumerate(LISTS):
        a = axs[i, j]; q = s.sort_values(col, ascending=asc, kind="stable"); a.set_xlim(0, 1); a.set_ylim(-K - 0.5, 0.5 if yr in STAR else 0.0); a.axis("off")
        if yr in STAR:
            r = STAR[yr]; w = 0.33 * 100 * r.press / 18.5
            a.text(0.0, 0, f"*  {short(r.display_name)}", va="center", fontsize=11, color=INK, fontweight="bold")
            a.barh(0, w, left=0.52, height=0.62, facecolor="white", edgecolor=EDGE, lw=1.6, hatch="///"); a.text(0.52 + w + 0.01, 0, f"{100 * r.press:.1f}%", va="center", fontsize=10.5, color=INK, fontweight="bold")
        rec[f"rho_press_{col}"] = spearmanr(-q[col] if asc else q[col], q.press).statistic
        rec[f"rho_proe_{col}"] = spearmanr(-q[col] if asc else q[col], q.proe).statistic
        rec[f"rank_of_best_{col}"] = int(np.nonzero(q.index == best)[0][0]) + 1
        for n, r in enumerate(q.head(K).itertuples(), 1):
            hit = r.Index == best; w = 0.33 * 100 * r.press / 18.5
            a.text(0.0, -n, f"{n}. {short(r.display_name)}", va="center", fontsize=11, color=INK, fontweight="bold" if hit else "normal")
            a.barh(-n, w, left=0.52, height=0.62, color=EDGE if hit else "#cfcfcf"); a.text(0.52 + w + 0.01, -n, f"{100 * r.press:.1f}%", va="center", fontsize=10.5, color=INK, fontweight="bold" if hit else "normal")
        a.set_title((f"{yr} CLASS ({len(s)} ranked)\n" if j == 0 else "\n") + lab, fontsize=12.5, color=EDGE if j == 3 else INK)
    rows.append(rec)
# the 2024 class: how much of draft order's edge is Jared Verse (2nd edge drafted, 8th of 11 by Bend Signature)?  And the first six on each list: average pressure rate
nv = c[(c.draft_year == 2024) & (c.display_name != "Jared Verse")]
V24 = pd.DataFrame([dict(list=lab, rho_2024_without_verse=spearmanr(-nv[col] if asc else nv[col], nv.press).statistic,
                         **{f"first6_{k}_{y}": (q6.press.mean() if k == "simple" else (q6.press * q6.rushes).sum() / q6.rushes.sum()) for y in (2023, 2024, 2025)
                            for q6 in [c[c.draft_year == y].sort_values(col, ascending=asc, kind="stable").head(6)] for k in ("simple", "weighted")}) for col, asc, lab in LISTS])
V24.to_csv(f"{TAB}/t_r19_rerank_checks.csv", index=False); out["rerank_checks"] = V24
B = pd.DataFrame(rows); B.to_csv(f"{TAB}/t_round8b_boards.csv", index=False); out["boards"] = B
title(fig, "The re-rank: each class by Bend Signature, next to where they were drafted",
      "The % is each player's NFL pressure rate so far (2023-2025 seasons). Blue = the best rate among the ranked players in that class.\n"
      "Edge rushers only: interior linemen are drafted for more than pressure. First six on each list, among players with an NFL Combine Bend Signature.")
fig.text(0.125, 0.05, "* Will Anderson (pick 3) did not run Run the Hoop, so he has no NFL Combine Bend Signature and no rank here.\n   His in-game Bend Signature is 2nd of our 33 edge rushers, behind only Chop Robinson.",
         fontsize=11.5, color=INK)
save(fig, "fig9_edge_boards")

for k, v in out.items():
    print("\n==", k); print(v.round(3).to_string(index=False))
