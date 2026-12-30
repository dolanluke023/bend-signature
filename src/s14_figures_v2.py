"""Step 14. Round-7 figures, now SUPPLEMENTARY (round 8 replaced them with s16): figS8 dose curve, figS4 one SD,
figS9 reliability curves, figS10 Combine measures ranked, figS11 GM boards (draft slot + Bend Signature). OL quadrants dropped.
Original notes: Round-7 figures: every chart split edge vs interior and readable in about 20 seconds.
Technical detail lives in the write-up text, not on the charts.

 fig3_dose_response   Pressure rate across the rush-level Bend Index range, one panel per role, +1 SD called out
 figS4_one_sd         How big is 1 SD? Every player's career Bend on an SD scale: average rusher vs top-10% rusher
 fig5_stabilization   Rushes needed before a player's average is 70% reliable: Bend vs pressure, per role
 fig6_oline_quadrants Pressure vs the best offensive lines (x) and the worst (y), per role; top-third benders in colour
 fig7_combine_drills  Every NFL Combine number ranked by how well it orders players by NFL pressure, per role
 fig8_boards_by_class The NFL's board vs the GM's board inside each draft class (2023, 2024, 2025), top 8
"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from adjustText import adjust_text
from common import TAB, FIG

EDGE, INT, GRAYD, GRAYL = "#257de0", "#f47230", "#7a7a7a", "#c9c9c9"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
ROLE_C = {"Edge": EDGE, "Interior": INT}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": "#bdbdbd", "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "savefig.dpi": 200, "savefig.bbox": "tight", "axes.titleweight": "bold", "axes.titlesize": 13,
                     "axes.titlelocation": "left"})


def title(fig, t, s=None, y=None):
    """Headline + one-line subtitle placed in points above the highest axes title, so they never collide."""
    from matplotlib.transforms import offset_copy
    fig.canvas.draw(); rd = fig.canvas.get_renderer()
    top = max([a.get_position().y1 for a in fig.axes] + [fig.transFigure.inverted().transform((0, a.title.get_window_extent(rd).y1))[1]
                                                          for a in fig.axes if a.get_title(loc="left") or a.get_title(loc="center")])
    fig.text(0.01, top, t, ha="left", va="bottom", fontsize=16, fontweight="bold", color=INK,
             transform=offset_copy(fig.transFigure, fig=fig, y=(24 + 15 * s.count("\n") + 16) if s else 16, units="points"))
    if s: fig.text(0.01, top, s, ha="left", va="bottom", fontsize=11, color=INK2,
                   transform=offset_copy(fig.transFigure, fig=fig, y=18, units="points"))


def save(fig, name):
    fig.savefig(f"{FIG}/{name}.png", facecolor="white"); plt.close(fig); print("saved", name)


# ================= fig3 dose response, one panel per role
dr = pd.read_csv(f"{TAB}/v_E_dose_response.csv"); dec = pd.read_csv(f"{TAB}/v_E_deciles.csv")
rx = pd.read_parquet(f"{TAB}/rushes_xp.parquet")
fig, axs = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw=dict(wspace=0.18))
for a, role in zip(axs, ["Edge", "Interior"]):
    c = ROLE_C[role]; s = dr[dr.role == role]; q = dec[dec.role == role]
    s = s[s.bend_idx <= q.bend_idx.max() * 1.15]
    m, sd = rx[rx.role == role].bend_idx.mean(), rx[rx.role == role].bend_idx.std()
    p0, p1 = (100 * np.interp(v, s.bend_idx, s.press) for v in (m, m + sd))
    a.fill_between(s.bend_idx, 100 * s.lo, 100 * s.hi, color=c, alpha=0.15, lw=0)
    a.plot(s.bend_idx, 100 * s.press, color=c, lw=2.6)
    a.scatter(q.bend_idx, 100 * q.press, s=40, color=c, edgecolor="white", lw=1.5, zorder=3)
    for v, p_, lab in [(m, p0, "average rush"), (m + sd, p1, "+1 SD")]:
        a.vlines(v, 0, p_, color=INK2, lw=1.2, ls=":"); a.scatter(v, p_, s=90, color=INK, zorder=4)
        a.annotate(f"{lab}\n{p_:.1f}%", (v, p_), xytext=(-8, 12), textcoords="offset points", ha="right", fontsize=10.5, color=INK, fontweight="bold")
    a.text(0.97, 0.06, f"+1 SD of Bend =\n+{p1 - p0:.1f} percentage points\nof pressure ({(p1 / p0 - 1) * 100:.0f}% more)",
           transform=a.transAxes, ha="right", va="bottom", fontsize=12, fontweight="bold", color=c,
           bbox=dict(boxstyle="round,pad=0.5", fc="white", ec=c, lw=1.5))
    a.set_title(role); a.set_xlabel("Bend Index on the rush"); a.set_ylim(0, None); a.set_xlim(0, None)
axs[0].set_ylabel("Pressure rate (%)")
title(fig, "More bend, more pressure: one standard deviation (SD) is a lot",
      "Line = model of pressure rate at each Bend level (band = 95% range); dots = groups of real rushes. 27,222 rushes, 2023-2025.")
save(fig, "figS8_dose_curve")

# ================= figS4 how big is 1 SD (career Bend), per role
P = pd.read_csv(f"{TAB}/r_rankings.csv"); V = pd.read_csv(f"{TAB}/f_value_per_sd.csv").set_index("role")
fig, axs = plt.subplots(2, 1, figsize=(11, 5.6), gridspec_kw=dict(hspace=0.75))
rng = np.random.default_rng(7)
for a, role in zip(axs, ["Edge", "Interior"]):
    c = ROLE_C[role]; s = P[P.role == role]; v = V.loc[role]
    z = (s.bend - s.bend.median()) / v.bend_sd_player
    z90 = (s.bend.quantile(0.9) - s.bend.median()) / v.bend_sd_player
    a.scatter(z, rng.uniform(-0.25, 0.25, len(z)), s=40, color=c, alpha=0.55, edgecolor="white", lw=1)
    base = 100 * s.press.median()
    for x_, lab, p_, ha in [(0, "Average bender", base, "right"), (z90, "Top-10% bender", base + z90 * v.pp_per_sd, "left")]:
        a.vlines(x_, -0.45, 0.45, color=INK, lw=2.2)
        a.text(x_ + (0.05 if ha == "left" else -0.05), 0.5, f"{lab}\nexpected {p_:.1f}% pressure", ha=ha, va="bottom", fontsize=11, fontweight="bold", color=INK)
    a.annotate("", xy=(z90, -0.62), xytext=(0, -0.62), arrowprops=dict(arrowstyle="<->", color=c, lw=2.2))
    a.text(z90 / 2, -0.72, f"{z90:.1f} SD of Bend apart  =  +{z90 * v.pp_per_sd:.1f} percentage points of pressure ({100 * z90 * v.pp_per_sd / base:.0f}% more)",
           ha="center", va="top", fontsize=11, color=c, fontweight="bold")
    a.set_ylim(-1.15, 1.25); a.set_yticks([]); a.set_xlim(-3.2, 3.2); a.spines["left"].set_visible(False)
    a.set_xticks(range(-3, 4)); a.set_xticklabels([f"{k:+d} SD" if k else "0" for k in range(-3, 4)])
    a.set_title(f"{role}  ({len(s)} players; dot = one player's career Bend)", pad=8)
    a.grid(axis="y", visible=False)
title(fig, "How big is one SD? A top-10% bender sits about 1.3 SD above average",
      "Expected pressure = average rusher's pressure + the player-level Bend effect (edge +2.4, interior +1.4 percentage points per SD).")
save(fig, "figS4_one_sd")

# ================= fig5 stabilization, one panel per role
rel = pd.read_csv(f"{TAB}/v_F_reliability.csv"); rp = P.assign(rpg=P.rushes / P.games)
fig, axs = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw=dict(wspace=0.15))
n = np.arange(1, 451)
for a, role in zip(axs, ["Edge", "Interior"]):
    rpg = rp[(rp.role == role) & (rp.rushes >= 250)].rpg.median()
    for m, col, lab in [("bend_idx", ROLE_C[role], "Bend Index"), ("pressure", GRAYD, "Pressure rate")]:
        rr = rel[(rel.metric == m) & (rel.role == role)].iloc[0]
        r = n * rr.var_between / (n * rr.var_between + rr.var_within); n70 = rr.rushes_for_r70
        a.plot(n, r, color=col, lw=2.6)
        a.scatter([n70], [0.7], s=90, color=col, edgecolor="white", lw=2, zorder=4)
        a.annotate(f"{lab}: {n70:.0f} rushes\n(about {n70 / rpg:.0f} games)", (n70, 0.7), xytext=(-12, 14) if m == "pressure" else (10, 14), ha="right" if m == "pressure" else "left",
                   textcoords="offset points", fontsize=11, fontweight="bold", color=col)
    a.axhline(0.7, color="#bdbdbd", lw=1, ls="--"); a.set_ylim(0, 1); a.set_xlim(0, 450)
    a.set_title(role); a.set_xlabel("NFL rushes watched")
axs[0].set_ylabel("How trustworthy the player's average is\n(0 = noise, 1 = all signal)")
title(fig, "Judge Bend from a few games of tape; pressure needs a season",
      "Dot = the point where the average is 70% signal. Games = median rushes per game for our full-time rushers.")
save(fig, "figS9_stabilization_curve")

# ================= fig7 Combine drills ranked, per role
C = pd.read_csv(f"{TAB}/c_players.csv")
LAB = {"bend_signature": "Bend Signature (Burst + Hoop)", "hoop_g": "Hoop Bend G (tracking)", "drill_burst": "Drill Burst (tracking)",
       "ngs_athleticism_score": "NGS Athleticism Score", "forty": "40-yard dash", "ten_yd_split": "10-yard split",
       "broad_jump": "Broad jump", "vertical": "Vertical jump", "three_cone": "3-cone", "short_shuttle": "Short shuttle",
       "combine_weight": "Weight", "arm_length": "Arm length"}
TIMED = {"forty", "ten_yd_split", "three_cone", "short_shuttle"}
TRACK = {"bend_signature", "hoop_g", "drill_burst"}
rows = []
for role in ["Edge", "Interior"]:
    s0 = C[C.role == role]
    for v, lab in LAB.items():
        s = s0.dropna(subset=[v])
        if len(s) < 12: continue
        rows.append(dict(role=role, metric=v, label=lab, n=len(s), rho=spearmanr((-1 if v in TIMED else 1) * s[v], s.proe).statistic))
CR = pd.DataFrame(rows); CR.to_csv(f"{TAB}/f_combine_measures_by_role.csv", index=False)
fig, axs = plt.subplots(1, 2, figsize=(13, 5.8), gridspec_kw=dict(wspace=0.75))
for a, role in zip(axs, ["Edge", "Interior"]):
    s = CR[CR.role == role].sort_values("rho")
    cols = [ROLE_C[role] if m in TRACK else GRAYL for m in s.metric]
    a.barh(range(len(s)), s.rho, color=cols, height=0.7)
    a.set_yticks(range(len(s))); a.set_yticklabels([f"{i}. {l}" + (f"  (n={nn})" if nn < s.n.max() else "") for i, l, nn in zip(range(len(s), 0, -1), s.label, s.n)], fontsize=10.5)
    for i, (v, nn) in enumerate(zip(s.rho, s.n)):
        a.text(v + (0.015 if v >= 0 else -0.015), i, f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right", fontsize=9.5, color=INK)
    a.axvline(0, color=INK2, lw=1); a.grid(axis="y", visible=False); a.set_xlim(-0.6, 0.75)
    a.set_title(f"{role} ({s.n.max()} players)"); a.set_xlabel("Rank agreement with NFL pressure\n(0 = none, 1 = identical order)")
title(fig, "Which NFL Combine numbers best predict NFL pressure?",
      "Color = drills read from Combine tracking. Timed drills flipped so faster = higher. Fewer players ran some timed drills (n shown).\nSmall groups: read the order, not the decimals.")
save(fig, "figS10_combine_ranking")

# ================= fig8 boards by draft class

c = pd.read_csv(f"{TAB}/c_players.csv")
c["draft_pct"] = 1 - c.pick.rank(pct=True); c["bs_pct"] = c.bend_signature.rank(pct=True); c["gm_score"] = (c.draft_pct + c.bs_pct) / 2
c["hit"] = (c.nfl_proe_pct > 50).astype(int)
K = 8; HIT, MISS = INT, "#b5b5b5"
def boards(wide):
    fig, axs = plt.subplots(1, 3, figsize=(24, 6.6), gridspec_kw=dict(wspace=0.02)) if wide else plt.subplots(3, 1, figsize=(11, 15), gridspec_kw=dict(hspace=0.42))
    rows = []
    for a, yr in zip(axs, [2023, 2024, 2025]):
        s = c[c.draft_year == yr].copy()
        s["nr"] = s.pick.rank(method="first").astype(int); s["gr"] = s.gm_score.rank(ascending=False, method="first").astype(int)
        L, R = s[s.nr <= K].sort_values("nr"), s[s.gr <= K].sort_values("gr")
        for r in s.itertuples():
            if r.nr <= K and r.gr <= K:
                a.plot([0, 1], [-r.nr, -r.gr], color=HIT if r.hit else MISS, lw=1.6, alpha=0.6)
        for df, x, col, ha in [(L, 0, "nr", "right"), (R, 1, "gr", "left")]:
            for r in df.itertuples():
                y = -getattr(r, col); cc = HIT if r.hit else MISS
                a.scatter(x, y, s=110, color=cc, edgecolor="white", lw=1.5, zorder=3)
                pk = f"pick {int(r.pick)}" if r.pick < 260 else "undrafted"
                a.text(x + (-0.06 if ha == "right" else 0.06), y, f"{r.display_name} ({pk})", ha=ha, va="center", fontsize=9.5,
                       color=INK if r.hit else INK2, fontweight="bold" if r.hit else "normal")
        h1, h2 = int(L.hit.sum()), int(R.hit.sum())
        r1, r2 = spearmanr(-s.pick, s.proe).statistic, spearmanr(s.gm_score, s.proe).statistic
        rows.append(dict(draft_year=yr, players=len(s), nfl_top8_hits=h1, gm_top8_hits=h2, rho_nfl=r1, rho_gm=r2, median_rushes=s.rushes.median()))
        a.text(-0.06, 0.1, f"NFL draft order: {h1} of {K} hits", ha="right", va="bottom", fontsize=11.5, fontweight="bold", color=INK)
        a.text(1.06, 0.1, f"GM board: {h2} of {K} hits", ha="left", va="bottom", fontsize=11.5, fontweight="bold", color=HIT)
        a.set_title(f"{yr} class ({len(s)} DL)\nrank agreement with NFL pressure: {r1:+.2f} -> {r2:+.2f}" if wide else
                    f"{yr} draft class ({len(s)} DL)\nrank agreement with NFL pressure, whole class: {r1:+.2f} (NFL) -> {r2:+.2f} (GM)", loc="center", pad=10, fontsize=13 if wide else 12.5)
        a.set_xlim(-1.5, 2.5); a.set_ylim(-K - 0.6, 1.0); a.axis("off")
    pd.DataFrame(rows).to_csv(f"{TAB}/b_hits_by_class.csv", index=False)
    fig.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=HIT, ms=10, label="Hit: above-median NFL pressure for his role"),
                        plt.Line2D([], [], marker="o", ls="", color=MISS, ms=10, label="Miss")],
               loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.02 if wide else 0.06), fontsize=11)
    fig.subplots_adjust(bottom=0.1 if wide else 0.08)
    title(fig, "Draft him here instead of there: the GM's board inside each class",
          "Each class's top 8 DL by actual draft order (left) and by the GM's board (right).\nGM board = draft position + Bend Signature, equal weight, nothing fitted.")
    save(fig, "figS11_gm_boards_wide" if wide else "figS11_gm_boards")
    return rows


boards(True); rows = boards(False)
print(pd.DataFrame(rows).to_string(index=False)); print(CR.sort_values(["role", "rho"], ascending=[True, False]).round(2).to_string(index=False))
