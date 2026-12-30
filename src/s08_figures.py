"""Step 8. Figures that stay from earlier rounds (round-7 versions of the others are in s14_figures_v2.py).

 fig5_league_2021     League-wide 2021 (BDB 2023 data): named stars + our players projected from their Bend, edge and interior panels
 Supplementary (repo only): figS1 Bend vs adjusted pressure 2023-25, figS2 EPS bars, figS3 tie-breaker,
                            figS5 Chop Robinson hoop rep vs game rush (static paths + animated GIF with a Bend meter)
"""
import numpy as np, pandas as pd, duckdb, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from adjustText import adjust_text
from common import TAB, FIG, RAW_DIR, track_file, kinematics, held_turn, SNAP_EVENTS, SUS, cut_point

# ---------- style (validated reference palette: blue = Edge, orange = Interior; one-hue ramp for tiers)
EDGE, INT, AQUA = "#257de0", "#f47230", "#00b894"
TIER = {"Strong": "#0d3b78", "Average": "#4a8fe0", "Weak": "#a9cbf2"}   # dark = toughest protection
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
fams = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams.update({"font.family": "Inter" if "Inter" in fams else "DejaVu Sans", "font.size": 10.5,
                     "axes.edgecolor": "#bdbdbd", "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.dpi": 150, "savefig.dpi": 200,
                     "savefig.bbox": "tight", "axes.titleweight": "semibold", "axes.titlesize": 12, "axes.titlelocation": "left"})
ROLE_C = {"Edge": EDGE, "Interior": INT}


def title(fig, t, s):
    fig.suptitle(t, x=0.01, ha="left", fontsize=14, fontweight="bold", color=INK, y=1.02)
    fig.text(0.01, 0.975, s, ha="left", va="top", fontsize=10, color=INK2)


def save(fig, name):
    fig.savefig(f"{FIG}/{name}.png", facecolor="white"); plt.close(fig); print("saved", name)


names = pd.read_csv(f"{RAW_DIR}/players.csv")[["nfl_id", "display_name"]]

# ================= fig1 paths
CHOP = 57142
con = duckdb.connect()
hoop = con.execute(f"""select draft_year, event_id, attempt, epoch_ms(time)/1000.0 ts, x, y from read_csv('{RAW_DIR}/combine_tracking.csv', nullstr='NA', sample_size=-1)
                     where nfl_id={CHOP} and drill_name='RUN_THE_HOOP_DRILL' and entity_type='PLAYER' order by event_id, attempt, time""").df()
best = None
for k, p in hoop.groupby(["event_id", "attempt"]):
    kk = kinematics(p.ts.values, p.x.values, p.y.values, p.ts.values[0])
    G, V, j = held_turn(kk.acc_lat.values, kk.speed.values)
    if best is None or G > best[0]: best = (G, V, j, kk)
r = pd.read_parquet(f"{TAB}/rushes_xp.parquet")
cand = r[(r.nfl_id == CHOP) & (r.pressure == 1)].sort_values("bend_idx", ascending=False).iloc[0]
gp = con.execute(f"""select epoch_ms(time)/1000.0 ts, x, y, event from read_csv('{track_file(int(cand.season))}', nullstr='NA', sample_size=-1)
                   where nfl_id={CHOP} and game_id={int(cand.game_id)} and play_id={int(cand.play_id)} order by time""").df()
sn = np.nonzero(np.isin(gp.event.values, SNAP_EVENTS))[0][0]
gk = kinematics(gp.ts.values, gp.x.values, gp.y.values, gp.ts.values[sn])
gk = gk[(gk.t >= 0) & (gk.t <= min(cand.t_release, 3.0))].reset_index(drop=True)
w = (gk.t <= 2.0).values
Gg, Vg, jg = held_turn(gk.acc_lat.values[w], gk.speed.values[w])

def bend_trace(al, sp, sus=SUS):
    """Bend Index of every half-second window: weakest same-direction turn force in it x mean speed."""
    out = np.full(len(al), np.nan)
    for k in range(len(al) - sus + 1):
        w = al[k:k + sus]; out[k] = max(w.min(), (-w).min(), 0) * sp[k:k + sus].mean()
    return out


fig = plt.figure(figsize=(13, 5.2))
gs = fig.add_gridspec(1, 3, width_ratios=[1, 0.75, 1.25], wspace=0.28)
ax = [fig.add_subplot(gs[k]) for k in range(3)]
# (a) Combine: Run the Hoop path
hk, hj = best[3], best[2]
hx, hy = hk.x.values - hk.x.values[0], hk.y.values - hk.y.values[0]
ax[0].plot(hx, hy, color="#bdbdbd", lw=2); ax[0].scatter(hx, hy, s=9, color="#9e9e9e", zorder=2)
ax[0].plot(hx[hj:hj + SUS], hy[hj:hj + SUS], color=INT, lw=5, solid_capstyle="round", zorder=3)
ax[0].scatter(hx[0], hy[0], s=50, color=INK, zorder=4)
ax[0].annotate("start", (hx[0], hy[0]), xytext=(-8, 6), textcoords="offset points", ha="right", color=INK2, fontsize=9)
ax[0].set_title(f"COMBINE: Run the Hoop ({int(hoop.draft_year.iloc[0])})", fontsize=11)
# (b) NFL: the same player's rush, drawn on the field (yard lines every 5), rushing up the page
fx = gk.x.values - gk.x.values[0]; sgn = 1 if fx[-1] >= 0 else -1
gx, gy = (gk.y.values - gk.y.values[0]) * sgn, fx * sgn
ax[1].set_facecolor("#eef6ee")
for yl in np.arange(-5, 20, 5): ax[1].axhline(yl, color="white", lw=2.2, zorder=0)
ax[1].axhline(0, color="#7aa37a", lw=1.2, ls="--", zorder=1); ax[1].text(0.03, -0.3, "his spot at the snap", transform=ax[1].get_yaxis_transform(), ha="left", va="top", fontsize=8, color="#4f7a4f")
ax[1].plot(gx, gy, color="#9e9e9e", lw=2); ax[1].scatter(gx, gy, s=9, color="#7a7a7a", zorder=2)
ax[1].plot(gx[jg:jg + SUS], gy[jg:jg + SUS], color=INT, lw=5, solid_capstyle="round", zorder=3)
ax[1].scatter(gx[0], gy[0], s=50, color=INK, zorder=4)
ax[1].annotate("snap", (gx[0], gy[0]), xytext=(8, -4), textcoords="offset points", ha="left", color=INK2, fontsize=9)
tp = cand.get("time_to_pressure", np.nan)
if pd.notna(tp):
    kp = int(np.argmin(np.abs(gk.t.values - tp)))
    ax[1].scatter(gx[kp], gy[kp], s=140, marker="*", color=INK, zorder=5)
    ax[1].annotate(f"pressure\n{tp:.1f} s", (gx[kp], gy[kp]), xytext=(8, -2), textcoords="offset points", fontsize=9, color=INK)
ax[1].grid(False); ax[1].set_title(f"NFL: {int(cand.season)} wk {int(cand.week)} vs {cand.offense}", fontsize=11)
for a in ax[:2]:
    a.set_aspect("equal"); a.set_xlabel("yards"); a.set_ylabel("yards")
# both path panels on one yard scale
span = max(max(np.ptp(a.get_xlim()), np.ptp(a.get_ylim())) for a in ax[:2])
for a in ax[:2]:
    cx, cy = np.mean(a.get_xlim()), np.mean(a.get_ylim()); a.set_xlim(cx - span / 2, cx + span / 2); a.set_ylim(cy - span / 2, cy + span / 2)
# (c) the signature: Bend Index of every half-second window over time, Combine vs game
ht = hk.t.values - hk.t.values[0]
tr_h = bend_trace(hk.acc_lat.values, hk.speed.values); tr_g = bend_trace(gk.acc_lat.values, gk.speed.values)
ax[2].plot(ht, tr_h, color=INK2, lw=2, label="Combine hoop rep")
ax[2].plot(gk.t.values, tr_g, color=INT, lw=2.6, label="NFL rush (from the snap)")
ax[2].axvspan(0, 2.0, color=INT, alpha=0.06, lw=0); ax[2].text(1.0, 0.02, "game window:\nsnap to 2.0 s", transform=ax[2].get_xaxis_transform(), ha="center", va="bottom", fontsize=8.5, color=INK2)
for t0, v, c in [(ht[hj], best[0] * best[1], INK2), (gk.t.values[jg], Gg * Vg, INT)]:
    ax[2].scatter(t0, v, s=60, color=c, edgecolor="white", lw=1.5, zorder=4)
    ax[2].annotate(f"{v:.1f}", (t0, v), xytext=(6, 4), textcoords="offset points", fontsize=10, fontweight="bold", color=c)
ax[2].set_xlim(0, max(ht.max(), 3.0)); ax[2].set_ylim(0, None)
ax[2].set_xlabel("seconds"); ax[2].set_ylabel("Bend Index of each half-second\n(held turn force x speed)")
ax[2].legend(frameon=False, loc="upper right", fontsize=9, bbox_to_anchor=(1, 0.9))
ax[2].set_title("The same peak: Bend Index over time", fontsize=11)
title(fig, "Chop Robinson's turn in Indianapolis is the turn that beat New England",
      f"Orange = the half-second he held his hardest turn without slowing. Combine: {best[0]:.1f} yd/s² x {best[1]:.1f} yd/s; NFL: {Gg:.1f} yd/s² x {Vg:.1f} yd/s. Same 10 Hz tracking, same code.")
save(fig, "figS5_bend_paths")

# ================= fig1 animated: the same two movements drawn in real time (Kaggle shows GIFs inline)
from matplotlib.animation import FuncAnimation, PillowWriter
T = max(len(hx), len(gx)) + 8
figA, axA = plt.subplots(1, 3, figsize=(11, 4.4), gridspec_kw=dict(width_ratios=[1, 0.8, 0.55], wspace=0.3))
for a, (x, y, lab) in zip(axA[:2], [(hx, hy, "COMBINE: Run the Hoop"), (gx, gy, f"NFL: vs {cand.offense}, {int(cand.season)} wk {int(cand.week)}")]):
    a.plot(x, y, color="#e3e3e3", lw=2); a.set_aspect("equal"); a.set_title(lab, fontsize=11); a.set_xticks([]); a.set_yticks([])
    for sp_ in a.spines.values(): sp_.set_visible(False)
    a.grid(False)
axA[1].set_facecolor("#eef6ee")
spanA = max(np.ptp(hx), np.ptp(hy), np.ptp(gx), np.ptp(gy)) + 3   # one yard scale for both panels, zoomed to the paths
for a, (x, y) in zip(axA[:2], [(hx, hy), (gx, gy)]):
    a.set_xlim(np.mean([x.min(), x.max()]) - spanA / 2, np.mean([x.min(), x.max()]) + spanA / 2)
    a.set_ylim(np.mean([y.min(), y.max()]) - spanA / 2, np.mean([y.min(), y.max()]) + spanA / 2)
axA[0].text(0.02, 0.02, "same yard scale in both panels", transform=axA[0].transAxes, fontsize=8, color=INK2)
trail = [axA[0].plot([], [], color=INK2, lw=2.5)[0], axA[1].plot([], [], color=INK2, lw=2.5)[0]]
hot = [axA[0].plot([], [], color=INT, lw=6, solid_capstyle="round")[0], axA[1].plot([], [], color=INT, lw=6, solid_capstyle="round")[0]]
dot = [axA[0].scatter([], [], s=80, color=INK, zorder=5), axA[1].scatter([], [], s=80, color=INK, zorder=5)]
bars = axA[2].bar(["Combine", "NFL"], [0, 0], color=[INK2, INT], width=0.6)
peak = [axA[2].text(k, 0, "", ha="center", va="bottom", fontsize=12, fontweight="bold") for k in range(2)]
axA[2].set_ylim(0, 32); axA[2].set_title("Bend meter\n(best half-second so far)", fontsize=10.5); axA[2].grid(axis="x", visible=False)
star = axA[1].scatter([], [], s=220, marker="*", color=INK, zorder=6)
figA.suptitle("Same turn, same number: Chop Robinson at the Combine and on Sunday", x=0.02, ha="left", fontsize=13, fontweight="bold")
seq = [(hx, hy, hj, tr_h), (gx, gy, jg, tr_g)]
def frame(i):
    for k, (x, y, j, tr) in enumerate(seq):
        n = min(i + 1, len(x)); trail[k].set_data(x[:n], y[:n]); dot[k].set_offsets([[x[n - 1], y[n - 1]]])
        if n >= j + SUS: hot[k].set_data(x[j:j + SUS], y[j:j + SUS])
        best_so_far = np.nanmax(tr[:max(n - SUS + 1, 1)]) if n >= SUS else 0
        if k == 1: best_so_far = np.nanmax(tr[:max(min(n, int(np.sum(gk.t.values <= 2.0))) - SUS + 1, 1)]) if n >= SUS else 0
        bars[k].set_height(best_so_far); peak[k].set_y(best_so_far + 0.5); peak[k].set_text(f"{best_so_far:.1f}")
    if pd.notna(tp) and i >= kp: star.set_offsets([[gx[kp], gy[kp]]])
    return trail + hot + dot + list(bars) + peak + [star]
anim = FuncAnimation(figA, frame, frames=T + 15, blit=False)
anim.save(f"{FIG}/figS5_bend_turn.gif", writer=PillowWriter(fps=10), dpi=90)
plt.close(figA); print("saved figS5_bend_turn.gif")

# ================= fig4 bend vs adjusted pressure
P = pd.read_csv(f"{TAB}/r_rankings.csv")
fig, ax = plt.subplots(1, 2, figsize=(11, 5))
rc = pd.read_csv(f"{TAB}/r_rank_corr.csv")
for a, role in zip(ax, ["Edge", "Interior"]):
    s = P[P.role == role]; c = ROLE_C[role]
    a.scatter(s.bend, 100 * s.adj_press_eb, s=np.clip(s.rushes / 6, 15, 200), color=c, alpha=0.8, edgecolor="white", lw=1.5)
    b, m0 = np.polyfit(s.bend, 100 * s.adj_press_eb, 1); xx = np.linspace(s.bend.min(), s.bend.max(), 10)
    a.plot(xx, b * xx + m0, color=c, lw=1.5, ls="--")
    lab = pd.concat([s.nsmallest(6, "rank_bend"), s.nsmallest(4, "rank_adj_press_eb"), s.nlargest(3, "rank_bend"),
                     s[s.display_name.isin(["Byron Young", "Lukas Van Ness"])]]).drop_duplicates("nfl_id")
    texts = [a.text(r.bend, 100 * r.adj_press_eb, r.display_name, fontsize=8.5, color=INK) for r in lab.itertuples()]
    adjust_text(texts, x=s.bend.values, y=100 * s.adj_press_eb.values, ax=a, min_arrow_len=0, arrowprops=dict(arrowstyle="-", color="#7a7a7a", lw=0.6))
    rr = rc[(rc.role == role) & (rc.metric == "bend") & (rc.outcome == "adj_press")].iloc[0]
    a.set_title(f"{role} ({len(s)} players)   Spearman ρ = {rr.spearman:.2f} [{rr.lo:.2f}, {rr.hi:.2f}]", fontsize=11)
    a.set_xlabel("Career Bend Index (mean per rush)"); a.set_ylabel("Opponent-adjusted pressure rate (%, shrunk)")
title(fig, "The best benders are the best pass rushers", "Players with 100+ rushes, 2023-2025. Dot size = rushes. Pressure adjusted for situation and the opponent's pass protection, shrunk for sample size.")
save(fig, "figS1_bend_vs_pressure_2023_25")

# ================= fig6 EPS
E = pd.read_csv(f"{TAB}/f_eps_players.csv"); E = E[E.n >= 250]
TH = {"High": INT, "Mid": "#f7a77e", "Low": "#c9c9c9"}
fig, axs = plt.subplots(1, 2, figsize=(14, 7), gridspec_kw={"wspace": 0.45})
for a, role in zip(axs, ["Edge", "Interior"]):
    s = E[E.role == role].sort_values("eps_press_season400")
    a.barh(range(len(s)), s.eps_press_season400, color=[TH[t] for t in s.bend_third], height=0.7)
    a.set_yticks(range(len(s))); a.set_yticklabels(s.display_name, fontsize=9.5); a.axvline(0, color=INK2, lw=1)
    for i, v in enumerate(s.eps_press_season400):
        a.text(v + (0.3 if v >= 0 else -0.3), i, f"{v:+.1f}", va="center", ha="left" if v >= 0 else "right", fontsize=8.5, color=INK)
    a.set_title(f"{role} ({len(s)} players, 250+ rushes)", fontsize=11); a.grid(axis="y", visible=False)
    a.set_xlabel("Expected points subtracted per 400 rushes")
    lo_, hi_ = a.get_xlim(); a.set_xlim(lo_ - 2, hi_ + 2)
from matplotlib.patches import Patch
axs[0].legend(handles=[Patch(color=TH[k], label=f"{k} Bend third") for k in ["High", "Mid", "Low"]], frameon=False, loc="lower right", fontsize=9)
title(fig, "EPS: the points a pass rusher takes off the scoreboard",
      f"EPS = (pressures - expected pressures) x {E.eps_value_of_pressure.iloc[0]:.2f} EP per pressure. Colour = player's Bend Index third within role.")
save(fig, "figS2_eps")

# ================= fig8 tie-breaker
tb = pd.read_csv(f"{TAB}/f_tiebreaker.csv"); fm = pd.read_csv(f"{TAB}/f_forecast_models.csv"); ch = pd.read_csv(f"{TAB}/f_tiebreaker_change.csv").iloc[0]
fig, ax = plt.subplots(figsize=(8.6, 4.8))
thirds = ["Low", "Mid", "High"]
for k, (half, c) in enumerate([("Lower Bend", "#9e9e9e"), ("Higher Bend", INT)]):
    s = tb[tb.bend_half == half].set_index("press_third").loc[thirds]
    x = np.arange(3) + (k - 0.5) * 0.28
    for xi, (a, b) in zip(x, zip(s.press_now, s.press_future)):
        ax.annotate("", xy=(xi, 100 * b), xytext=(xi, 100 * a), arrowprops=dict(arrowstyle="-|>", color=c, lw=2.2, mutation_scale=14))
    ax.scatter(x, 100 * s.press_now, s=50, color="white", edgecolor=c, lw=2, zorder=3)
    ax.scatter(x, 100 * s.press_future, s=70, color=c, edgecolor="white", lw=1.5, zorder=4, label=f"{half} (within the same pressure third)")
ax.set_xticks(range(3)); ax.set_xticklabels([f"{t} current pressure" for t in thirds])
ax.set_ylabel("Pressure rate (%)  hollow = now, solid = later")
ax.legend(frameon=False, loc="upper left", fontsize=9)
b = fm[(fm.outcome == "press_f_z") & (fm.predictors == "Both")].iloc[0]
ax.text(0.98, 0.04, f"Holding current pressure fixed, +1 SD Bend -> +{b.b_bend_z:.2f} SD future pressure (95% CI {b.lo_bend_z:.2f}-{b.hi_bend_z:.2f})\n"
        f"Higher-Bend players rose {100 * ch.change_higher:+.1f} pp, lower-Bend fell {100 * ch.change_lower:+.1f} pp ({int(ch.decision_points)} player decision points)",
        transform=ax.transAxes, ha="right", fontsize=9, bbox=dict(boxstyle="round,pad=0.4", fc="white", ec=GRID))
title(fig, "Same pressure rate? Bet on the better bender",
      "Mid-season (wk 1-9 -> wk 10-18) and off-season (year -> next year) decision points; players split at the Bend median inside each pressure third.")
save(fig, "figS3_tiebreaker")

# ================= fig4 league-wide replication (2021, Big Data Bowl 2023 data; written by s11)
import os
if os.path.exists(f"{TAB}/e_players_2021.csv"):
    V = pd.read_csv(f"{TAB}/e_players_2021.csv"); rho = pd.read_csv(f"{TAB}/e_rho_2021.csv").set_index("role")
    comps = pd.read_csv(f"{TAB}/e_comps.csv")
    VETS = {"Edge": ["Myles Garrett", "T.J. Watt", "Von Miller", "Maxx Crosby", "Trey Hendrickson", "Micah Parsons"],
            "Interior": ["Aaron Donald", "Jonathan Allen", "Javon Hargrave", "Cameron Heyward", "Jeffery Simmons", "Greg Gaines", "J.J. Watt"]}
    OURS = {"Edge": ["Chop Robinson", "Will Anderson", "Byron Young", "Lukas Van Ness"],
            "Interior": ["Braden Fiske", "Dante Stills", "Byron Murphy", "T'Vondre Sweat"]}
    OUR_C = "#00a37a"   # aqua-green = our 2023-25 rushers, projected
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 5.6), gridspec_kw=dict(wspace=0.2))
    for ax, role in zip(axs, ["Edge", "Interior"]):
        g = V[V.role == role]; c = ROLE_C[role]
        # Bend -> pressure line fitted on 2021 veterans, with a 95% bootstrap band for the line
        b1, b0 = np.polyfit(g.bend, 100 * g.press, 1)
        xs = np.linspace(min(g.bend.min(), comps[comps.role == role].bend.min()), g.bend.max(), 80)
        bs = np.array([np.polyval(np.polyfit(h.bend, 100 * h.press, 1), xs) for h in
                       (g.sample(len(g), replace=True, random_state=k) for k in range(500))])
        ax.fill_between(xs, np.percentile(bs, 2.5, 0), np.percentile(bs, 97.5, 0), color=c, alpha=0.12, lw=0)
        ax.plot(xs, b0 + b1 * xs, color=c, lw=2)
        ax.scatter(g.bend, 100 * g.press, s=22, color=c, alpha=0.25, edgecolor="none")
        e = g[g.displayName.isin(VETS[role])]
        ax.scatter(e.bend, 100 * e.press, s=80, color=c, edgecolor="white", lw=2, zorder=3)
        look = g[g.displayName.isin(["Haason Reddick", "Alex Highsmith", "Josh Uche"])] if role == "Edge" else g.iloc[:0]
        if len(look):   # top-third Bend, below-median pressure: the players worth a second look
            x0, y1 = cut_point(g.bend, 2, 3), 100 * g.press.median()
            q = g[(g.bend >= x0) & (100 * g.press < y1)]      # the box is drawn just around the players in that corner
            ax.add_patch(plt.Rectangle((x0 - 0.05, 100 * q.press.min() - 0.7), q.bend.max() + 0.2 - x0, y1 - 100 * q.press.min() + 0.7, facecolor="#ffd98a", alpha=0.18, lw=0, zorder=0))
            ax.text(x0 + 0.1, 100 * q.press.min() - 1.0, "High Bend Index, lower pressure:\npotential hidden gems", ha="left", va="top", fontsize=8.5, color="#8a6200")
            ax.scatter(look.bend, 100 * look.press, s=80, color="#c98500", edgecolor="white", lw=2, zorder=3); e = pd.concat([e, look])
            # the opposite corner: bottom-third Bend, above-median pressure = possible regression candidates
            RED = "#b3392f"; x1 = cut_point(g.bend, 1, 3); top = 26.5; left = 3.3; q = g[(g.bend <= x1) & (100 * g.press > y1)]
            ax.add_patch(plt.Rectangle((q.bend.min() - 0.15, y1), x1 - q.bend.min() + 0.2, 100 * q.press.max() + 0.7 - y1, facecolor="#f2b5ab", alpha=0.22, lw=0, zorder=0)); ax.set_xlim(left, g.bend.max() + 0.7); ax.set_ylim(-1, top)
            ax.text(left + 0.1, 100 * q.press.max() + 1.0, "Lower Bend Index, high pressure:\npossible regression candidates", ha="left", va="bottom", fontsize=8.5, color=RED)
            risk = g[g.displayName.isin(["Jadeveon Clowney", "Jonathan Greenard", "Tyus Bowser"])]
            ax.scatter(risk.bend, 100 * risk.press, s=80, color=RED, edgecolor="white", lw=2, zorder=3); e = pd.concat([e, risk])
        o = comps[comps.display_name.isin(OURS[role])].copy(); o["proj"] = b0 + b1 * o.bend
        ax.scatter(o.bend, o.proj, s=90, marker="D", facecolor="white", edgecolor=OUR_C, lw=2.2, zorder=4)
        # hand-placed names (points from the dot), so the figure looks the same on every machine
        at = {"Myles Garrett": (8, 8), "Maxx Crosby": (-8, 9), "Trey Hendrickson": (10, 0), "Von Miller": (0, -14), "T.J. Watt": (2, -14), "Micah Parsons": (-4, 13),
              "Haason Reddick": (10, 0), "Alex Highsmith": (10, 0), "Josh Uche": (10, 0), "Jadeveon Clowney": (-9, 7), "Jonathan Greenard": (-9, -12), "Tyus Bowser": (-9, 0),
              "Chop Robinson": (14, -9), "Will Anderson": (0, -122), "Byron Young": (-17, -76), "Lukas Van Ness": (-76, -58),
              "Aaron Donald": (-9, -8), "Jonathan Allen": (0, 11), "Javon Hargrave": (-9, 5), "Cameron Heyward": (-9, 4), "Jeffery Simmons": (-9, 4), "Greg Gaines": (-6, -14), "J.J. Watt": (4, 11),
              "Braden Fiske": (10, -8), "Dante Stills": (10, -9), "Byron Murphy": (10, -10), "T'Vondre Sweat": (10, -10)}
        pts = [(q.displayName, q.bend, 100 * q.press, INK, "normal") for q in e.itertuples()] + [(q.display_name, q.bend, q.proj, OUR_C, "bold") for q in o.itertuples()]
        for nm, px, py, col, wt in pts:
            dx, dy = at[nm]; far = abs(dy) > 25
            ax.annotate(nm, (px, py), xytext=(dx, dy), textcoords="offset points", ha="center" if far else "right" if dx < -5 else "left" if dx > 5 else "center", va="center", fontsize=9, color=col, fontweight=wt,
                        zorder=6, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6, shrinkB=6) if far else None)
        rr = rho.loc[role]
        ax.set_title(f"{role} ({int(rr.players)} rushers)", fontsize=13, color=c)
        ax.set_xlabel("In-game Bend Index, average of all rushes (adjusted for alignment)"); ax.set_ylabel("Pressure rate, 2021 (%, PFF)")
    h = [plt.Line2D([], [], marker="o", ls="", color=INK2, mec="white", mew=1.5, ms=10, label="Named 2021 rusher"),
         plt.Line2D([], [], marker="o", ls="", color=INK2, alpha=0.35, ms=6, label="Other 2021 rushers"),
         plt.Line2D([], [], marker="D", ls="", mfc="white", mec=OUR_C, mew=2, ms=9, label="Our player: projected 2021 pressure from his in-game Bend Index"),
         plt.Line2D([], [], color=INK2, lw=2, label="2021 trend")]
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, fontsize=10.5, bbox_to_anchor=(0.5, -0.06))
    title(fig, "The most elite pass rushers in football bend",
          "Every 2021 rusher with 80+ rushes, weeks 1-8 (Big Data Bowl 2023 tracking, PFF pressure).\n"
          "2021 is before our NFL Combine data starts, so every point is scored on game rushes.")
    fig.subplots_adjust(top=0.85)
    save(fig, "fig5_league_2021")

