"""Shared paths, kinematics and metric definitions for the Bend Index project.

Everything is computed from x, y and time only, with ONE smoothing routine, so the Combine
(10 Hz Zebra) and NFL games (10 Hz NGS) are measured identically.
"""
import os
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

# ---------------------------------------------------------------- paths
# RAW_DIR must hold the competition CSVs (players.csv, games.csv, player_play.csv, combine_*.csv,
# game_tracking_2023.csv, game_tracking_2024.csv, game_tracking_2025.csv).
_KAGGLE = "/kaggle/input/nfl-big-data-bowl-2027"
RAW_DIR = os.environ.get("BDB_RAW_DIR", _KAGGLE if os.path.isdir(_KAGGLE) else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "raw"))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.environ.get("BDB_OUT_DIR", os.path.join(ROOT, "outputs"))
TAB = os.path.join(OUT, "tables")
FIG = os.path.join(OUT, "figures")
EXT = os.path.join(ROOT, "data", "external")
CACHE = os.environ.get("BDB_CACHE_DIR", os.path.join(ROOT, "data", "cache"))
for _d in (TAB, FIG, EXT, CACHE):
    os.makedirs(_d, exist_ok=True)


def track_file(season):
    """Game tracking CSV for a season (2025 may sit beside the main folder)."""
    for d in (RAW_DIR, os.path.dirname(RAW_DIR)):
        f = os.path.join(d, f"game_tracking_{season}.csv")
        if os.path.exists(f):
            return f
    raise FileNotFoundError(f"game_tracking_{season}.csv not found near {RAW_DIR}")


# ---------------------------------------------------------------- settings
HZ = 10.0                 # both sources are 10 Hz
SG_WINDOW, SG_POLY = 7, 2 # Savitzky-Golay: 0.7 s local quadratic -> position, velocity, acceleration
SUS = 5                   # 0.5 s = 5 frames: a turn must be HELD this long to count as bend
BEND_WINDOW = 2.0         # s after the snap: Bend Index is measured before most pressures happen
BURST_SEC = 1.0           # s after the snap (games) / first motion (Combine)
ONSET_SPEED = 1.0         # yd/s, Combine "first motion"
MAX_SPEED = 13.0          # yd/s (26.6 mph): faster smoothed speed = chip glitch -> play dropped
SNAP_EVENTS = ("ball_snap", "snap_direct")
RELEASE_EVENTS = ("pass_forward", "pass_shovel", "qb_sack", "qb_strip_sack", "run", "qb_spike",
                  "qb_slide", "lateral", "handoff", "run_attempt")
# Plays after a return from a long injury are excluded (nfl_id, season, first week excluded).
INJURY_EXCLUDE = [(56086, 2025, 1), (55877, 2025, 12)]


def regrid(t, x, y):
    """Uniform 0.1 s grid (linear fill of the rare dropped frame)."""
    dt = 1.0 / HZ
    if len(t) < 2 or np.allclose(np.diff(t), dt, atol=1e-3):
        return t, x, y
    tg = np.arange(t[0], t[-1] + dt / 2, dt)
    return tg, np.interp(tg, t, x), np.interp(tg, t, y)


def kinematics(t, x, y, t0):
    """Smoothed speed, path distance and signed lateral (centripetal) acceleration.

    acc_lat = (v x a)/|v|  (+ = turning clockwise). It is the force that bends the path:
    speed^2 / turn radius. Returns DataFrame indexed by frame with t relative to t0.
    """
    t, x, y = regrid(np.asarray(t, float), np.asarray(x, float), np.asarray(y, float))
    dt = 1.0 / HZ
    w = SG_WINDOW if len(t) >= SG_WINDOW else (len(t) if len(t) % 2 else len(t) - 1)
    p = min(SG_POLY, w - 1)
    sg = lambda v, d: savgol_filter(v, w, p, deriv=d, delta=dt, mode="interp")
    xs, ys, vx, vy, ax, ay = sg(x, 0), sg(y, 0), sg(x, 1), sg(y, 1), sg(x, 2), sg(y, 2)
    sp = np.hypot(vx, vy)
    alat = -(vx * ay - vy * ax) / np.maximum(sp, 0.05)
    dist = np.r_[0.0, np.cumsum(np.hypot(np.diff(xs), np.diff(ys)))]
    return pd.DataFrame(dict(t=t - t0, x=xs, y=ys, speed=sp, acc_lat=alat, dist=dist))


def held_turn(alat, speed, sus=SUS):
    """Strongest lateral acceleration held in ONE direction for `sus` consecutive frames.

    For each direction we take the rolling minimum of the signed lateral acceleration over
    `sus` frames (the force that was present for the whole half second) and keep its maximum.
    Returns (G yd/s^2, V yd/s mean speed during that half second, start index).
    """
    if len(alat) < sus:
        return np.nan, np.nan, -1
    best, j0 = -np.inf, 0
    for sgn in (1, -1):
        r = pd.Series(sgn * np.asarray(alat)).rolling(sus).min().values
        j = int(np.nanargmax(r))
        if r[j] > best:
            best, j0 = r[j], j - sus + 1
    G = max(best, 0.0)
    V = float(np.mean(speed[j0:j0 + sus]))
    return G, V, j0


def zscore(s):
    return (s - s.mean()) / s.std()


def in_game_bend_signature(rushes, players):
    """In-game Bend Signature: the SAME two measurements as at the NFL Combine, read on NFL rushes.

    turn = turning force held one direction for 0.5 s (bend_g; Hoop Bend G in the drill), first step = speed 1.0 s in (speed_1s; Drill Burst in the
    drills). Each is averaged over a player's rushes, z-scored within role, and the two are averaged equally. `players` needs nfl_id and role.
    """
    m = rushes.groupby("nfl_id")[["bend_g", "speed_1s"]].mean().reindex(players.nfl_id)
    role = players.set_index("nfl_id").role
    return m.groupby(role).transform(zscore).mean(axis=1)


# ---------------------------------------------------------------- group cuts (same answer on every library version)
def rank_groups(s, k, labels=None):
    """Split players or rushes into k equal groups, lowest first, using whole-number arithmetic only.
    pd.qcut computes its cut points in floating point, so a player sitting exactly on a cut could land on
    either side depending on the pandas/numpy version. Here a value on a cut always goes to the lower group."""
    s = pd.Series(s); r = s.round(10).rank(method="first"); n = int(r.notna().sum())
    g = r.map(lambda v: np.nan if pd.isna(v) else max(-(-((int(v) - 1) * k) // max(n - 1, 1)), 1) - 1)
    codes = g.fillna(-1).astype(int).to_numpy()
    return pd.Series(pd.Categorical.from_codes(codes, categories=list(labels) if labels is not None else list(range(k)), ordered=True), index=s.index)


def cut_point(s, num, den):
    """The num/den quantile (linear interpolation) with an exact position: a value ON the cut is returned untouched."""
    v = np.sort(pd.Series(s).dropna().to_numpy(float)); q, rem = divmod((len(v) - 1) * num, den)
    return float(v[q]) if rem == 0 else float(v[q] + (v[q + 1] - v[q]) * rem / den)


def top_third(s):
    """True for the best third (average rank above 2/3 of the group), compared in whole numbers."""
    s = pd.Series(s); return (2 * s.round(10).rank()).round() * 3 > 4 * s.notna().sum()
