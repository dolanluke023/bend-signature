"""Step 13. Movement pictures: the NFL Combine turn shows up again on Sunday, and a live two-rusher race.

 figS6_movement_aligned.png  Byron Young, Lukas Van Ness, Chop Robinson: best Run-the-Hoop rep (top) and highest-Bend
                            pressure rush (bottom), each rotated so travel starts to the right and the bend turns left,
                            all on one yard scale with field lines; black = the held half-second.
 figS7_race_chop_vs_tavius.gif/.mp4  Chop Robinson (2024 wk 5 vs NE, pressure at 1.7 s) and Tavius Robinson (2023 wk 4 vs CLE,
                            2nd-and-8 from an empty set, his typical Bend, no pressure before the throw at 4.2 s), released at
                            the same snap on one field with live counters, played at half speed.
"""
import numpy as np, pandas as pd, duckdb, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter, FFMpegWriter
from common import TAB, FIG, RAW_DIR, track_file, kinematics, held_turn, SNAP_EVENTS, SUS

INK, INK2, ORANGE, BLUE, TURF = "#14213D", "#5b6475", "#F47230", "#257de0", "#e9f2e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5})
con = duckdb.connect()
r = pd.read_parquet(f"{TAB}/rushes_xp.parquet")


def game_track(gid, pid, nid, season, t_end=3.0):
    g = con.execute(f"""select epoch_ms(time)/1000.0 ts, x, y, event from read_csv('{track_file(season)}', nullstr='NA', sample_size=-1)
                        where nfl_id={nid} and game_id={gid} and play_id={pid} order by time""").df()
    sn = np.nonzero(np.isin(g.event.values, SNAP_EVENTS))[0][0]
    k = kinematics(g.ts.values, g.x.values, g.y.values, g.ts.values[sn])
    return k[(k.t >= 0) & (k.t <= t_end + 1e-6)].reset_index(drop=True)


def best_hoop(nid):
    h = con.execute(f"""select event_id, attempt, epoch_ms(time)/1000.0 ts, x, y from read_csv('{RAW_DIR}/combine_tracking.csv', nullstr='NA', sample_size=-1)
                        where nfl_id={nid} and drill_name='RUN_THE_HOOP_DRILL' and entity_type='PLAYER' order by event_id, attempt, time""").df()
    best = None
    for _, p in h.groupby(["event_id", "attempt"]):
        k = kinematics(p.ts.values, p.x.values, p.y.values, p.ts.values[0])
        G, V, j = held_turn(k.acc_lat.values, k.speed.values)
        if best is None or G * V > best[0] * best[1]: best = (G, V, j, k)
    return best


def orient(k, j):
    """Start at (0,0); first second of travel to the right; mirror so the held turn bends left (up)."""
    x, y = k.x.values - k.x.values[0], k.y.values - k.y.values[0]
    i = min(10, len(x) - 1); a = np.arctan2(y[i], x[i])
    xr, yr = x * np.cos(-a) - y * np.sin(-a), x * np.sin(-a) + y * np.cos(-a)
    if np.mean(k.acc_lat.values[j:j + SUS]) > 0: yr = -yr       # + = clockwise (right turn): mirror
    return xr, yr


# ================= aligned paths, three players
PL = [(55942, "Byron Young", 2024100609, 1325, 2024), (55877, "Lukas Van Ness", 2025101209, 2505, 2025),
      (57142, "Chop Robinson", 2024100605, 4093, 2024)]
picks = pd.read_csv(f"{TAB}/r_rankings.csv").set_index("nfl_id")
fig, axs = plt.subplots(2, 3, figsize=(11.5, 8.4), gridspec_kw=dict(hspace=0.32, wspace=0.08))
fig.subplots_adjust(left=0.02, right=0.98, top=0.83, bottom=0.02)
for c, (nid, name, gid, pid, season) in enumerate(PL):
    hk = best_hoop(nid); gk = game_track(gid, pid, nid, season)
    w = (gk.t <= 2.0).values; Gg, Vg, jg = held_turn(gk.acc_lat.values[w], gk.speed.values[w])
    for row, (k, j, G, V, lab) in enumerate([(hk[3], hk[2], hk[0], hk[1], "NFL Combine: Run the Hoop"),
                                              (gk, jg, Gg, Vg, f"NFL game: {season} wk {int(r[(r.game_id == gid) & (r.play_id == pid)].week.iloc[0])}, pressure")]):
        a = axs[row, c]; x, y = orient(k, j)
        a.set_facecolor(TURF)
        for yl in range(-5, 16, 5): a.axvline(yl, color="white", lw=2, zorder=0)
        a.plot(x, y, color="#9aa3b2", lw=2.5, zorder=2)
        a.plot(x[j:j + SUS], y[j:j + SUS], color=INK, lw=6, solid_capstyle="round", zorder=3)
        a.scatter(0, 0, s=40, color=INK2, zorder=4)
        a.set_xlim(-2, 14); a.set_ylim(-5, 9); a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
        for s_ in a.spines.values(): s_.set_visible(False)
        a.set_title(f"{name} (pick {int(picks.loc[nid, 'draft_overall_pick'])})\n{lab}" if row == 0 else lab, fontsize=10.5, loc="left", color=INK)
        a.text(13.6, -4.6, f"Bend Index {G * V:.0f}", ha="right", fontsize=12, fontweight="bold", color=ORANGE if row else INK)
fig.suptitle("The NFL Combine turn shows up again on Sunday", x=0.02, ha="left", fontsize=15, fontweight="bold", color=INK, y=0.985)
fig.text(0.02, 0.945, "Top: each player's best Run-the-Hoop rep. Bottom: his highest-Bend pressure rush. Black = the half-second he held his hardest turn.\n"
         "Every path starts at the dot, travels right, and is turned so the bend goes left; one yard scale, lines every 5 yards.",
         fontsize=10, color=INK2, va="top")
fig.savefig(f"{FIG}/figS6_movement_aligned.png", dpi=200, bbox_inches="tight", facecolor="white"); plt.close(fig)
print("saved figS6_movement_aligned")

# ================= live race: Chop Robinson vs Tavius Robinson, same snap, one field
RACE = [dict(nid=57142, name="Chop Robinson", gid=2024100605, pid=4093, season=2024, note="2024 wk 5 vs NE", col=ORANGE, press=1.7, out=None),
        dict(nid=55989, name="Tavius Robinson", gid=2023100104, pid=3028, season=2023, note="2023 wk 4 vs CLE", col=BLUE, press=None, out=4.2)]
T_END = 3.0
for R in RACE:
    k = game_track(R["gid"], R["pid"], R["nid"], R["season"], T_END)
    x, y = k.x.values - k.x.values[0], k.y.values - k.y.values[0]
    up = np.sign(x[-1]) or 1.0
    vx, vy = y * up, x * up                       # upfield = up the page
    if vx[-1] > 0: vx = -vx                        # both finish to the left (toward the QB's spot)
    R.update(k=k, px=vx, py=vy)
    tr = np.full(len(k), 0.0)                      # best held-turn x speed so far (Bend meter), snap to 2.0 s window
    for i in range(len(k)):
        w = min(i + 1, int((k.t <= 2.0).sum()))
        if w >= SUS:
            G, V, _ = held_turn(k.acc_lat.values[:w], k.speed.values[:w]); tr[i] = G * V
        else:
            tr[i] = 0
    R["meter"] = np.maximum.accumulate(tr)
n = min(len(R["k"]) for R in RACE)
fig = plt.figure(figsize=(12, 6.75))
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.8], wspace=0.15)
axF = [fig.add_subplot(gs[0]), fig.add_subplot(gs[1])]; axM = fig.add_subplot(gs[2])
lims = (min(min(R["px"].min() for R in RACE), -2) - 1.5, max(max(R["px"].max() for R in RACE), 2) + 1.5)
ylim = (-3.5, max(R["py"].max() for R in RACE) + 3)
art = []
for a, R in zip(axF, RACE):
    a.set_facecolor(TURF); a.set_xlim(*lims); a.set_ylim(*ylim); a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
    for s_ in a.spines.values(): s_.set_visible(False)
    for yl in np.arange(0, ylim[1], 5): a.axhline(yl, color="white", lw=2.2, zorder=0)
    a.axhline(0, color="#7aa37a", lw=1.4, ls="--", zorder=1)
    a.set_title(f"{R['name']}\n{R['note']}", fontsize=12, fontweight="bold", color=R["col"], loc="left")
    ln, = a.plot([], [], color=R["col"], lw=3.5, zorder=3); dot = a.scatter([], [], s=140, color=R["col"], edgecolor="white", lw=2, zorder=5)
    txt = a.text(0.97, 0.97, "", transform=a.transAxes, va="top", ha="right", fontsize=11, family="DejaVu Sans Mono", color=INK,
                 bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#d0d6de"))
    flag = a.text(0.5, 0.03, "", transform=a.transAxes, ha="center", va="bottom", fontsize=13, fontweight="bold", color=INK)
    star = a.scatter([], [], s=420, marker="*", color=INK, zorder=6)
    art.append((ln, dot, txt, flag, star))
bars = axM.bar([0, 1], [0, 0], color=[R["col"] for R in RACE], width=0.6)
vals = [axM.text(i, 0, "", ha="center", va="bottom", fontsize=16, fontweight="bold", color=INK) for i in range(2)]
axM.set_xticks([0, 1]); axM.set_xticklabels([R["name"].split()[0] for R in RACE], fontsize=11)
axM.set_ylim(0, 32); axM.set_title("Bend meter\n(hardest held turn x speed,\nfirst 2 seconds)", fontsize=11, color=INK)
for s_ in ["top", "right"]: axM.spines[s_].set_visible(False)
clock = fig.text(0.5, 0.94, "", ha="center", fontsize=18, fontweight="bold", color=INK)
fig.text(0.02, 0.015, "NFL tracking, 10 frames a second, played at half speed. Both rushes start at the snap from the same side; white lines every 5 yards.",
         fontsize=9, color=INK2)


def frame(i):
    i = min(i, n - 1); out = []
    for (ln, dot, txt, flag, star), R, b, v in zip(art, RACE, bars, vals):
        k = R["k"]; ln.set_data(R["px"][:i + 1], R["py"][:i + 1]); dot.set_offsets([[R["px"][i], R["py"][i]]])
        t = k.t.values[i]
        txt.set_text(f"yards  {k.dist.values[i]:5.1f}\nmph    {k.speed.values[i] * 2.045:5.1f}")
        star.set_offsets(np.empty((0, 2))); flag.set_text("")
        if R["press"] is not None and t >= R["press"] - 1e-6:
            kp = int(np.argmin(np.abs(k.t.values - R["press"]))); star.set_offsets([[R["px"][kp], R["py"][kp]]]); flag.set_text(f"PRESSURE at {R['press']:.1f} s")
        elif R["press"] is None and t >= T_END - 0.05:
            flag.set_text(f"no pressure\n(ball out at {R['out']:.1f} s)")
        b.set_height(R["meter"][i]); v.set_y(R["meter"][i] + 0.4); v.set_text(f"{R['meter'][i]:.1f}")
    clock.set_text(f"{k.t.values[i]:.1f} s after the snap")
    return []


frames = list(range(n)) + [n - 1] * 25
anim = FuncAnimation(fig, frame, frames=len(frames), init_func=lambda: [])
anim._func = lambda f: frame(frames[f])
anim.save(f"{FIG}/figS7_race_chop_vs_tavius.gif", writer=PillowWriter(fps=5), dpi=80)
anim.save(f"{FIG}/figS7_race_chop_vs_tavius.mp4", writer=FFMpegWriter(fps=5, bitrate=3000), dpi=160)
plt.close(fig); print("saved figS7_race_chop_vs_tavius")
