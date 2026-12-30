"""Step 15. Movement figures: the same turn at the NFL Combine and in an NFL game, in the TV view.

 fig1_same_turn.png         Byron Young, Lukas Van Ness, Chop Robinson. Per row: Run the Hoop rep turned so its scored half-second
                            points the same way as the game turn | the NFL rush in the TV view (offense right, rusher moves left to
                            right around the tackle to the QB) | NFL pressure rate and where he ranks among our edge rushers.
 fig1_same_turn_chop.png    The same, Chop Robinson only (deck).
 fig2_chop_live.gif/.mp4    Chop's hoop rep and a 2025 wk 4 pressure on the Jets drawn live, half speed, with the Bend Index of every turn below.
                            Chosen because the tackle in front of him (Armand Membou, 7th pick in 2025) is tracked on the play.
 fig10_chop_vs_latu.png     Deck only. Same draft, same position: Laiatu Latu (pick 15) vs Chop Robinson (pick 21).
"""
import numpy as np, pandas as pd, duckdb, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter, FFMpegWriter
from common import TAB, FIG, RAW_DIR, track_file, kinematics, held_turn, SNAP_EVENTS, SUS, in_game_bend_signature, cut_point

INK, INK2, ORANGE, BLUE, TURF, GRAY = "#14213D", "#5b6475", "#F47230", "#257de0", "#e9f2e6", "#9aa3b2"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
con = duckdb.connect()
r = pd.read_parquet(f"{TAB}/rushes_xp.parquet")
C = pd.read_csv(f"{TAB}/c_players.csv").set_index("display_name")
T = pd.read_csv(f"{TAB}/r_gm_tiers.csv").set_index("display_name")


def best_hoop(nid):
    h = con.execute(f"""select event_id, attempt, epoch_ms(time)/1000.0 ts, x, y from read_csv('{RAW_DIR}/combine_tracking.csv', nullstr='NA', sample_size=-1)
                        where nfl_id={nid} and drill_name='RUN_THE_HOOP_DRILL' and entity_type='PLAYER' order by event_id, attempt, time""").df()
    best = None
    for _, p in h.groupby(["event_id", "attempt"]):
        k = kinematics(p.ts.values, p.x.values, p.y.values, p.ts.values[0])
        G, V, j = held_turn(k.acc_lat.values, k.speed.values)
        if best is None or G * V > best[0] * best[1]: best = (G, V, j, k)
    return best


def game(gid, pid, nid, season, t_end=3.0):
    g = con.execute(f"""select nfl_id, epoch_ms(time)/1000.0 ts, x, y, event from read_csv('{track_file(season)}', nullstr='NA', sample_size=-1)
                        where game_id={gid} and play_id={pid} order by nfl_id, time""").df()
    me = g[g.nfl_id == nid]
    sn = np.nonzero(np.isin(me.event.values, SNAP_EVENTS))[0][0]; t0 = me.ts.values[sn]
    k = kinematics(me.ts.values, me.x.values, me.y.values, t0)
    k = k[(k.t >= 0) & (k.t <= t_end + 1e-6)].reset_index(drop=True)
    w = (k.t <= 2.0).values; G, V, j = held_turn(k.acc_lat.values[w], k.speed.values[w])
    others = {o: d.assign(t=d.ts - t0).query("t >= -1e-6 and t <= @t_end + 1e-6") for o, d in g[g.nfl_id != nid].groupby("nfl_id")}
    return G, V, j, k, others


def turf(a, lim=None):
    a.set_facecolor(TURF); a.set_xticks([]); a.set_yticks([]); a.set_aspect("equal")
    for s_ in a.spines.values(): s_.set_visible(False)


PL = [("Byron Young", 2024100609, 1325, 2024), ("Lukas Van Ness", 2025101209, 2505, 2025), ("Chop Robinson", 2024100605, 4093, 2024)]
P = {}
for name, gid, pid, season in PL:
    nid = int(C.loc[name, "nfl_id"]); P[name] = dict(hoop=best_hoop(nid), game=game(gid, pid, nid, season), gid=gid, pid=pid, season=season, nid=nid)
RK = pd.read_csv(f"{TAB}/r_rankings.csv"); RK = RK[RK.role == "Edge"].set_index("display_name")
RK["gs"] = in_game_bend_signature(r, RK).values; RK["pr"], RK["gr"] = RK.press.rank(ascending=False), RK.gs.rank(ascending=False)
CE = C[(C.role == "Edge") & C.bend_signature.notna()].copy(); CE["sr"] = CE.bend_signature.rank(ascending=False)
# Order among the edge rushers taken in that draft (every team's picks, not only our sample). Draft picks: nflverse / Pro Football
# Reference; edge rusher = listed at edge by both NFL Next Gen Stats and PFF. 30 were taken in 2023 and 20 in 2024.
EDGE_ORDER = {"Lukas Van Ness": (3, 30, 2023), "Byron Young": (13, 30, 2023), "Chop Robinson": (4, 20, 2024)}
nth = lambda n: f"{int(n)}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(int(n) % 10, 'th')}"


def tv(k, j):
    """TV view: upfield = right, rusher starts at (0,0), mirrored so the scored turn bends down the page (toward the QB)."""
    x, y = k.x.values - k.x.values[0], k.y.values - k.y.values[0]
    up = np.sign(x[-1]) or 1.0; X, Y = x * up, y * up
    turn_down = np.mean(k.acc_lat.values[j:j + SUS]) > 0            # + = clockwise = down the page when heading right
    return (X, Y, 1) if turn_down else (X, -Y, -1)


def hoop_like(k, j, head):
    """Hoop rep mirrored to a clockwise turn, then rotated so the scored half-second starts on heading `head`."""
    x, y = k.x.values - k.x.values[0], k.y.values - k.y.values[0]
    if np.mean(k.acc_lat.values[j:j + SUS]) < 0: y = -y
    a = head - np.arctan2(y[j + 1] - y[j], x[j + 1] - x[j])
    return x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a)


def heading(X, Y, j): return np.arctan2(Y[j + 1] - Y[j], X[j + 1] - X[j])


def arrow(a, X, Y, j, col):
    e = min(j + SUS, len(X) - 1)
    a.plot(X[j:e + 1], Y[j:e + 1], color=col, lw=6, solid_capstyle="round", zorder=4)
    a.annotate("", xy=(X[e] + 1.6 * (X[e] - X[e - 1]), Y[e] + 1.6 * (Y[e] - Y[e - 1])), xytext=(X[e - 1], Y[e - 1]),
               arrowprops=dict(arrowstyle="-|>,head_width=0.55,head_length=0.8", color=col, lw=3), zorder=5)


def ghost(a, x, y, lab, dy=-1.15):
    a.scatter(x, y, s=330, facecolor="white", edgecolor=GRAY, lw=2, zorder=3); a.text(x, y + dy, lab, ha="center", va="center", fontsize=10, color=INK2, zorder=6)


def row(axs, name):
    d = P[name]; Gh, Vh, jh, kh = d["hoop"]; Gg, Vg, jg, kg, _ = d["game"]; m = 6.6
    X, Y, _s = tv(kg, jg); hX, hY = hoop_like(kh, jh, heading(X, Y, jg))
    z = axs[0]; z.axis("off"); z.set_xlim(0, 1); z.set_ylim(0, 1); o_, n_, yr_ = EDGE_ORDER[name]
    z.set_title(f"{name}\n{yr_} draft", loc="left", fontsize=12, color=INK, fontweight="bold")
    z.text(0.0, 0.80, f"Pick {int(C.loc[name, 'pick'])}", fontsize=34, fontweight="bold", color=INK, va="center"); z.text(0.0, 0.64, "overall", fontsize=12, color=INK2, va="center")
    z.text(0.0, 0.44, f"{nth(o_)} edge rusher", fontsize=17, fontweight="bold", color=INK, va="center"); z.text(0.0, 0.34, f"taken, out of {n_}", fontsize=12, color=INK2, va="center")
    a = axs[1]; turf(a); a.plot(hX, hY, color="#b9c2b4", lw=2); arrow(a, hX, hY, jh, ORANGE)
    cx, cy = (hX.max() + hX.min()) / 2, (hY.max() + hY.min()) / 2; a.set_xlim(cx - m, cx + m); a.set_ylim(cy - m, cy + m)
    a.set_title("NFL Combine:\nRun the Hoop", loc="left", fontsize=12, color=INK, fontweight="bold")
    b = axs[2]; turf(b); n = int(round(2.5 * 10)) + 1
    b.plot(X[:n], Y[:n], color="#8d9ab0", lw=2.2); arrow(b, X, Y, jg, BLUE); b.scatter(0, 0, s=45, color=INK, zorder=5)
    b.text(-0.3, 0.75, "rusher", ha="center", fontsize=10, color=INK)
    b.axvline(1.0, color="white", lw=2.5, zorder=0); mid = jg + SUS // 2
    b.set_xlim(-2, 11.2); b.set_ylim(min(Y[:n].min(), -4) - 2.6, max(Y[:n].max(), 0) + 2.2 + 0)
    lo, hi = b.get_ylim(); add = (13.2 - (hi - lo)) / 2; b.set_ylim(lo - add, hi + add)
    ghost(b, X[mid] - 1.2, Y[mid] - 2.0, "tackle"); e = jg + SUS; ghost(b, min(X[e] + 1.3, 10.2), Y[e] - 3.2, "QB")
    wk = int(r[(r.game_id == d["gid"]) & (r.play_id == d["pid"])].week.iloc[0])
    b.set_title(f"NFL game: {d['season']} week {wk} pressure\nTV view, offense on the right", loc="left", fontsize=12, color=INK, fontweight="bold")
    c = axs[3]; c.axis("off"); c.set_xlim(0, 1); c.set_ylim(0, 1); q = RK.loc[name]
    c.text(0.04, 0.80, f"{100 * q.press:.1f}%", fontsize=34, fontweight="bold", color=INK, va="center")
    c.text(0.04, 0.64, "NFL pressure rate", fontsize=12, color=INK2, va="center")
    for i, (lab, v, N) in enumerate([("Pressure rate", q.pr, len(RK)), ("Bend Signature:\nNFL Combine", CE.sr[name], len(CE)), ("Bend Signature:\nin-game", q.gr, len(RK))]):
        y = 0.44 - 0.15 * i
        c.text(0.04, y, lab, fontsize=10.5, color=INK, va="center"); c.text(0.98, y, f"{nth(v)} of {N}", fontsize=13, color=INK, fontweight="bold", va="center", ha="right")
    c.set_title("Where he ranks\namong our edge rushers", loc="left", fontsize=12, color=INK, fontweight="bold")


fig, axs = plt.subplots(3, 4, figsize=(16.2, 14), gridspec_kw=dict(hspace=0.24, wspace=0.08, width_ratios=[0.72, 1, 1, 1]))
for i, (name, *_ ) in enumerate(PL): row(axs[i], name)
fig.suptitle("The turn a rusher makes at the NFL Combine is the turn he makes on Sunday", x=0.125, ha="left", fontsize=17, fontweight="bold", color=INK, y=0.972)
fig.text(0.125, 0.945, "Thick arrow = the hardest turn held for half a second: orange at the NFL Combine, blue in an NFL game, turned to face the same way.\n"
         "White circles (tackle, QB) are drawn in for orientation; those two players are not tracked on these plays. Draft order counts players listed at edge by both Next Gen Stats and PFF.", fontsize=11, color=INK2, va="top")
fig.savefig(f"{FIG}/fig1_same_turn.png", dpi=170, bbox_inches="tight", facecolor="white"); plt.close(fig)
fig, axs = plt.subplots(1, 4, figsize=(18, 5.2), gridspec_kw=dict(wspace=0.08, width_ratios=[0.72, 1, 1, 1])); row(axs, "Chop Robinson")
fig.savefig(f"{FIG}/fig1_same_turn_chop.png", dpi=170, bbox_inches="tight", facecolor="white"); plt.close(fig)
print("saved fig1_same_turn")

# ================= Chop live: hoop rep and a rush on which the tackle is tracked
GID, PID, TACKLE = 2025092900, 1804, "Armand Membou"
row_ = r[(r.game_id == GID) & (r.play_id == PID) & (r.nfl_id == P["Chop Robinson"]["nid"])].iloc[0]
T_PRESS, CUT = float(row_.time_to_pressure), float(cut_point(r[r.role == "Edge"].bend_idx, 4, 5))
Gh, Vh, jh, kh = P["Chop Robinson"]["hoop"]; Gg, Vg, jg, kg, others = game(GID, PID, P["Chop Robinson"]["nid"], 2025, 3.4)
names = pd.read_csv(f"{RAW_DIR}/players.csv").set_index("nfl_id").display_name
tk = next(dd for o, dd in others.items() if names[o] == TACKLE)
gX, gY, sgn = tv(kg, jg); up = np.sign(kg.x.values[-1] - kg.x.values[0])
tX = np.interp(kg.t, tk.t, (tk.x - kg.x.values[0]) * up); tY = np.interp(kg.t, tk.t, (tk.y - kg.y.values[0]) * up * sgn)
hX, hY = hoop_like(kh, jh, heading(gX, gY, jg))


def turns(k):
    """Split a rep where the turn changes direction; score each separate turn with the same half-second rule. -> [(first frame, last frame, start of scored half-second)]"""
    sg = np.sign(k.acc_lat.values); cuts = np.r_[0, np.nonzero(np.diff(sg))[0] + 1, len(k)]
    return [(a, b, a + held_turn(k.acc_lat.values[a:b], k.speed.values[a:b])[2]) for a, b in zip(cuts[:-1], cuts[1:]) if b - a >= SUS]


def meter(k, a, b):
    """Best Bend Index so far within frames a..b, frame by frame (0 before the turn starts, then holds its final value)."""
    out = np.zeros(len(k))
    for n in range(len(k)):
        w = slice(a, min(n + 1, b))
        if w.stop - a >= SUS:
            G, V, _ = held_turn(k.acc_lat.values[w], k.speed.values[w]); out[n] = G * V
    return np.maximum.accumulate(out)


TH = turns(kh); assert len(TH) == 3 and TH[2][2] == jh, TH
MH = [meter(kh, a, b) for a, b, _ in TH]; mg = meter(kg, 0, int((kg.t <= 2.0 + 1e-6).sum())); th, tg = kh.t.values, kg.t.values
ts = np.arange(0, max(th[-1], tg[-1]) + 1e-6, 0.1)
fig = plt.figure(figsize=(12, 8.8)); gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.36], hspace=0.16, wspace=0.06, top=0.85, bottom=0.12, left=0.03, right=0.97)
aH, aG, mH, mG = (fig.add_subplot(gs[i, j]) for i in (0, 1) for j in (0, 1))
for a, X, Y in [(aH, hX, hY), (aG, np.r_[gX, tX], np.r_[gY, tY])]:
    turf(a); m = 6.4; cx, cy = (X.max() + X.min()) / 2, (Y.max() + Y.min()) / 2; a.set_xlim(cx - m * 1.12, cx + m * 1.12); a.set_ylim(cy - m, cy + m)
aH.set_title("NFL Combine: Run the Hoop", loc="left", fontsize=13, fontweight="bold", color=ORANGE)
aG.set_title("NFL game: 2025 week 4 vs the Jets (TV view)", loc="left", fontsize=13, fontweight="bold", color=BLUE)
aG.axvline(1.0, color="white", lw=2.5, zorder=0)
aH.plot(hX, hY, color="#cdd6c8", lw=1.5, zorder=1)
lnH, = aH.plot([], [], color=ORANGE, lw=4); dH = aH.scatter([], [], s=190, color=ORANGE, edgecolor="white", lw=2, zorder=5)
lnG, = aG.plot([], [], color=BLUE, lw=4); dG = aG.scatter([], [], s=190, color=BLUE, edgecolor="white", lw=2, zorder=5)
dT = aG.scatter([], [], s=230, color="#7a7a7a", edgecolor="white", lw=2, zorder=4); lT = aG.text(0, 0, "Membou (tackle)", fontsize=10.5, color=INK2, ha="center", va="top", zorder=6)
sH = aH.scatter([], [], s=480, marker="*", color=INK, edgecolor="white", lw=1.2, zorder=6); sG = aG.scatter([], [], s=480, marker="*", color=INK, edgecolor="white", lw=1.2, zorder=6)
flag = aG.text(0.97, 0.04, "", transform=aG.transAxes, ha="right", fontsize=14, fontweight="bold", color=INK)
PALE = "#f9b897"; B_ = []
for n_, (a_, b_, j_) in enumerate(TH):       # number each hoop turn on the path
    kk = j_ + SUS // 2; ox, oy = [(0, 1.0), (0, 1.0), (0.75, 0.75)][n_]
    aH.text(hX[kk] + ox, hY[kk] + oy, str(n_ + 1), ha="center", va="center", fontsize=13, fontweight="bold", color="white", zorder=7,
            bbox=dict(boxstyle="circle,pad=0.25", facecolor=ORANGE if n_ == 2 else "#c98f73", edgecolor="white"))
for a, rows in [(mH, [("Turn 1", PALE), ("Turn 2", PALE), ("Turn 3: his best", ORANGE)]), (mG, [("Best turn of the rush", BLUE)])]:
    a.set_xlim(0, 32); a.set_ylim(-0.55, 2.75); a.set_yticks([]); a.set_xticks([0, 10, 20, 30]); a.spines[["top", "right", "left"]].set_visible(False)
    if a is mG: a.plot([CUT, CUT], [-0.55, 0.75], color=INK2, lw=1.5, ls="--"); a.text(CUT, 0.85, f"top 20% of all edge rushes starts at {CUT:.1f}", fontsize=10.5, color=INK2, va="bottom", ha="left")
    a.set_xlabel("Bend Index of the turn (turning force x speed)", fontsize=11.5)
    for i, (lab, col) in enumerate(rows):
        y = len(rows) - 1 - i; B_.append((a.barh(y, 0, color=col, height=0.72)[0], a.text(0, y, "", va="center", fontsize=16, fontweight="bold", color=INK)))
        a.text(0.4, y, lab, va="center", fontsize=11, fontweight="bold", color=INK if col != BLUE else "white", zorder=5)
fig.text(0.03, 0.95, "Chop Robinson: the same turn, first in a drill, then around a tackle", fontsize=17, fontweight="bold", color=INK)
clock = fig.text(0.03, 0.905, "", fontsize=13, color=INK2)
fig.text(0.03, 0.015, "Star = the scored turn, his best of the rep. Half speed. The tackle, Armand Membou, was the 7th pick in 2025. Quarterbacks are not in the tracking data.", fontsize=10, color=INK2)


def draw(t):
    nh = max(min(int(np.searchsorted(th, t + 1e-6)) - 1, len(th) - 1), 0); ng = max(min(int(np.searchsorted(tg, t + 1e-6)) - 1, len(tg) - 1), 0)
    lnH.set_data(hX[:nh + 1], hY[:nh + 1]); dH.set_offsets([[hX[nh], hY[nh]]]); lnG.set_data(gX[:ng + 1], gY[:ng + 1]); dG.set_offsets([[gX[ng], gY[ng]]])
    dT.set_offsets([[tX[ng], tY[ng]]]); lT.set_position((tX[ng], tY[ng] - 0.55))
    for st, X, Y, j, n in [(sH, hX, hY, jh, nh), (sG, gX, gY, jg, ng)]:
        k = j + SUS // 2; st.set_offsets([[X[k], Y[k]]] if n >= j + SUS - 1 else np.empty((0, 2)))
    flag.set_text(f"PRESSURE at {T_PRESS:.1f} s" if tg[ng] >= T_PRESS - 1e-6 else "")
    for (b_, v_), val in zip(B_, (*[m_[nh] for m_ in MH], mg[ng])):
        b_.set_width(val); v_.set_x(val + 0.5); v_.set_text(f"{val:.1f}" if val > 0 else "")
    clock.set_text(f"Clock: {t:.1f} s"); return []


frames = list(ts) + [ts[-1]] * 20
anim = FuncAnimation(fig, lambda f: draw(frames[f]), frames=len(frames), init_func=lambda: [])
anim.save(f"{FIG}/fig2_chop_live.gif", writer=PillowWriter(fps=5), dpi=80)
anim.save(f"{FIG}/fig2_chop_live.mp4", writer=FFMpegWriter(fps=5, bitrate=3000), dpi=140)
draw(ts[-1]); fig.savefig(f"{FIG}/fig2_chop_live_still.png", dpi=130, facecolor="white"); plt.close(fig)
print("saved fig2_chop_live", dict(hoop_turns=[round(m_[-1], 1) for m_ in MH], hoop=round(Gh * Vh, 1), game=round(Gg * Vg, 1), game_turn=(round(tg[jg], 1), round(tg[jg + SUS - 1], 1)), pressure=T_PRESS, cut=round(CUT, 2)))

# ================= Chop vs Latu: same draft, same position
L = dict(nid=int(C.loc["Laiatu Latu", "nfl_id"])); L["hoop"] = best_hoop(L["nid"])
fig = plt.figure(figsize=(15, 6.4)); gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 0.12, 1.2], wspace=0.15)
for n, (name, hp, col) in enumerate([("Laiatu Latu", L["hoop"], INK2), ("Chop Robinson", P["Chop Robinson"]["hoop"], ORANGE)]):
    a = fig.add_subplot(gs[n]); turf(a); G_, V_, j_, k_ = hp
    x, y = k_.x.values - k_.x.values[0], k_.y.values - k_.y.values[0]
    i = min(10, len(x) - 1); an = np.arctan2(y[i], x[i]) - np.pi / 2; X, Y = x * np.cos(-an) - y * np.sin(-an), x * np.sin(-an) + y * np.cos(-an)
    a.plot(X, Y, color=GRAY, lw=2.2); a.plot(X[j_:j_ + SUS + 1], Y[j_:j_ + SUS + 1], color=ORANGE, lw=6, solid_capstyle="round")
    mm = max(np.ptp(X), np.ptp(Y)) / 2 + 0.8; cx_, cy_ = (X.max() + X.min()) / 2, (Y.max() + Y.min()) / 2
    a.set_xlim(cx_ - mm, cx_ + mm); a.set_ylim(cy_ - mm, cy_ + mm)
    c_ = C.loc[name]
    a.set_title(f"{name}\npick {int(c_.pick)}", loc="left", fontsize=13, fontweight="bold", color=INK if n == 0 else ORANGE)
    a.text(0.5, -0.04, f"Hoop Bend {G_ * V_:.0f}\nDrill Burst {c_.burst_pct:.0f}th percentile\nBend Signature {c_.cbs_pct:.0f}th percentile",
           transform=a.transAxes, ha="center", va="top", fontsize=11, color=INK)
sub = gs[3].subgridspec(3, 1, hspace=0.9)
rows_ = [("In the NFL (2024-25): pressure rate", 100 * T.loc["Laiatu Latu", "press"], 100 * T.loc["Chop Robinson", "press"], "{:.1f}%"),
         ("Pressure over expected", 100 * T.loc["Laiatu Latu", "proe"], 100 * T.loc["Chop Robinson", "proe"], "{:+.1f} percentage points"),
         ("EPS per season", T.loc["Laiatu Latu", "eps_season"], T.loc["Chop Robinson", "eps_season"], "{:+.1f} points")]
for i, (lab, l, c_, fmt) in enumerate(rows_):
    b = fig.add_subplot(sub[i]); top = max(l, c_) * 1.9
    b.barh([1, 0], [l, c_], color=["#b5b5b5", ORANGE], height=0.7)
    b.text(l + top * 0.02, 1, "Latu  " + fmt.format(l), va="center", fontsize=11, color=INK)
    b.text(c_ + top * 0.02, 0, "Chop  " + fmt.format(c_), va="center", fontsize=11, color=INK, fontweight="bold")
    b.set_xlim(0, top); b.set_yticks([]); b.set_xticks([]); b.spines[["top", "right", "bottom"]].set_visible(False)
    b.set_title(lab, loc="left", fontsize=12, color=INK, fontweight="bold" if i == 0 else "normal")
    if i == 0: hdr = b
fig.suptitle("Same draft, same position: the NFL Combine already showed who bends", x=0.01, ha="left", fontsize=17, fontweight="bold", color=INK, y=1.04)
fig.text(0.01, 0.965, "Left: each player's best Run the Hoop rep, the scored half-second in orange. Right: NFL results (EPS = expected points subtracted per 300-rush season).",
         fontsize=11, color=INK2)
fig.savefig(f"{FIG}/fig10_chop_vs_latu.png", dpi=170, bbox_inches="tight", facecolor="white"); plt.close(fig)
print("saved fig10_chop_vs_latu")
