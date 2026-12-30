"""Step 18. Top-20% bends (single rushes): who makes them, what they are worth, and whether the NFL Combine points to them.

Top bend = one rush with Bend Index in the top 20% of that role's rushes. A rush counts for the spot it was rushed from; a player is ranked only in
his main role, with 100+ rushes there (30 edge, 30 interior).
 t_r10_top_bend_players.csv   per player: top-bend rate, pressure on top_bend and other rushes, rank in the parts of Bend (force, speed, Burst)
 t_r10_top_bend_combine.csv   Drill Burst, Hoop Bend G and Bend Signature vs top-bend rate (rank correlation, thirds)
 t_r10_carryover.csv       NFL Combine Bend Signature vs in-game Bend Signature, and in-game Bend Signature vs pressure
 t_r10_rookie_later.csv    rookie-season Bend and pressure vs later seasons
 t_r10_edge_boards.csv     edge classes: rank match with NFL pressure for draft order and each NFL Combine measurement, with a direct test
 t_r10_high_bend_low_pressure_2021.csv   2021 edge rushers with top-third Bend and below-median pressure
"""
import os
import numpy as np, pandas as pd
from scipy.stats import spearmanr, rankdata
from common import TAB, in_game_bend_signature, cut_point, rank_groups, zscore

rng = np.random.default_rng(5); MIN = 100
r = pd.read_parquet(f"{TAB}/rushes_xp.parquet"); P = pd.read_csv(f"{TAB}/r_rankings.csv").set_index("nfl_id"); C = pd.read_csv(f"{TAB}/c_players.csv").set_index("nfl_id")
r["cut"] = r.groupby("role").bend_idx.transform(lambda s: cut_point(s, 4, 5)); r["top_bend"] = r.bend_idx >= r.cut
print("Top bends vs other rushes\n", r.groupby(["role", "top_bend"]).agg(cutoff=("cut", "first"), rushes=("pressure", "size"), pressure=("pressure", "mean"),
                                                               turning_force=("bend_g", "mean"), speed=("bend_v", "mean")).round(3))

# ---- players
rows = []
for role, d in r.groupby("role"):
    a = d.groupby("nfl_id").agg(rushes=("top_bend", "size"), top_bend_rate=("top_bend", "mean"), bend=("bend_idx", "mean"), turning_force=("bend_g", "mean"),
                                speed=("bend_v", "mean"), burst=("speed_1s", "mean"), press=("pressure", "mean"))
    a["press_top_bend"], a["press_other"] = d[d.top_bend].groupby("nfl_id").pressure.mean(), d[~d.top_bend].groupby("nfl_id").pressure.mean()
    a = a[(a.rushes >= MIN) & (P.role.reindex(a.index) == role)].copy()
    for c in ["top_bend_rate", "turning_force", "speed", "burst", "bend", "press"]: a[c + "_rank"] = a[c].rank(ascending=False)
    a.insert(0, "player", P.display_name.reindex(a.index)); a.insert(1, "role", role); a["bend_signature"] = C.bend_signature.reindex(a.index)
    a["drill_burst"], a["hoop_g"] = C.drill_burst.reindex(a.index), C.hoop_g.reindex(a.index); rows.append(a)
A = pd.concat(rows).sort_values(["role", "top_bend_rate"], ascending=[True, False]); A.to_csv(f"{TAB}/t_r10_top_bend_players.csv")
for role, a in A.groupby("role"):
    print(f"\n{role}: {len(a)} players; more pressure on his own top-bend rushes: {(a.press_top_bend > a.press_other).sum()}")
    print(a[["player", "rushes", "top_bend_rate", "press_top_bend", "press_other", "press", "top_bend_rate_rank", "turning_force_rank", "speed_rank", "burst_rank"]].head(8).round(3).to_string(index=False))

# ---- NFL Combine -> top-bend rate
rows = []
for role, a in A.groupby("role"):
    b = a.dropna(subset=["bend_signature"])
    for v in ["drill_burst", "hoop_g", "bend_signature"]:
        s = spearmanr(b[v], b.top_bend_rate); t = rank_groups(b[v], 3, labels=["low", "mid", "high"]); m = b.groupby(t, observed=True).top_bend_rate.mean()
        rows.append(dict(role=role, measure=v, players=len(b), rho=s.statistic, p=s.pvalue, **{f"top_bend_rate_{k}": m[k] for k in m.index}))
K = pd.DataFrame(rows); K.to_csv(f"{TAB}/t_r10_top_bend_combine.csv", index=False); print("\nNFL Combine -> top-bend rate\n", K.round(3).to_string(index=False))

# ---- does the movement carry over? NFL Combine Bend Signature vs in-game Bend Signature (same two measurements, same formula)
Q = P.copy(); Q["in_game"] = in_game_bend_signature(r, P.reset_index()); Q["in_game_rank"] = Q.groupby("role").in_game.rank(ascending=False); Q["drill_score"] = C.bend_signature.reindex(Q.index); rows = []
for role, g in Q.groupby("role"):
    h = g.dropna(subset=["drill_score"]); a, b = spearmanr(h.drill_score, h.in_game), spearmanr(g.in_game, g.press)
    rows.append(dict(role=role, players=len(h), rho_combine_in_game=a.statistic, p=a.pvalue, players_in_game=len(g), rho_in_game_pressure=b.statistic, p_pressure=b.pvalue))
h = Q.dropna(subset=["drill_score"]); x, y = (h.groupby("role")[v].rank(pct=True) for v in ("drill_score", "in_game")); a = spearmanr(x, y)
rows.append(dict(role="Both (ranked within role)", players=len(h), rho_combine_in_game=a.statistic, p=a.pvalue))
O = pd.DataFrame(rows); O.to_csv(f"{TAB}/t_r10_carryover.csv", index=False); print("\nNFL Combine score vs in-game score\n", O.round(3).to_string(index=False))
# size of the turn, drill vs game: Bend Index of the best hoop turn, of an average rush, and of each player's single best rush
rows = []
for role, g in Q.dropna(subset=["drill_score"]).groupby("role"):
    b = r[r.nfl_id.isin(g.index)].groupby("nfl_id").bend_idx; hoop = C.hoop_idx.reindex(g.index)
    rows.append(dict(role=role, players=len(g), drill=hoop.mean(), average_rush=b.mean().mean(), best_rush=b.max().mean(), best_rush_at_least_drill=int((b.max().reindex(g.index) >= hoop).sum())))
Z = pd.DataFrame(rows); Z.to_csv(f"{TAB}/t_r12_drill_vs_game_turn.csv", index=False); print("\nBend Index, drill vs game\n", Z.round(1).to_string(index=False))
print(Q[Q.role == "Edge"].sort_values("in_game_rank")[["display_name", "in_game_rank", "press"]].head(3).to_string(index=False))

# ---- rookie season vs later (75+ rushes in each part)
q = r[r.role == r.nfl_id.map(P.role)].copy(); q["rookie"] = q.season == q.nfl_id.map(P.draft_year if "draft_year" in P else C.draft_year)
w = q.groupby(["nfl_id", "rookie"]).agg(n=("pressure", "size"), press=("pressure", "mean"), bend=("bend_idx", "mean"), turn=("bend_g", "mean"), step=("speed_1s", "mean")).unstack()
Y = pd.DataFrame(dict(player=P.display_name.reindex(w.index), role=P.role.reindex(w.index), rookie_rushes=w[("n", True)], rookie_press=w[("press", True)], rookie_bend=w[("bend", True)],
                      later_rushes=w[("n", False)], later_press=w[("press", False)], later_bend=w[("bend", False)], turn=w[("turn", True)], step=w[("step", True)]))
Y = Y[Y.rookie_rushes >= 75]; Y["rookie_signature"] = Y.groupby("role")[["turn", "step"]].transform(zscore).mean(axis=1); Y.to_csv(f"{TAB}/t_r10_rookie_later.csv")
sd = q.groupby("nfl_id")[["bend_g", "speed_1s"]].mean().groupby(P.role).std()      # did the in-game Bend Signature rise after year one? (players with 75+ later rushes)
Y["signature_change"] = ((w[("turn", False)] - w[("turn", True)]) / Y.role.map(sd.bend_g) + (w[("step", False)] - w[("step", True)]) / Y.role.map(sd.speed_1s)) / 2
Y.to_csv(f"{TAB}/t_r10_rookie_later.csv"); l = Y[Y.later_rushes >= 75]; print("\nin-game Bend Signature rose after year one:", {k: f"{int((g.signature_change > 0).sum())} of {len(g)}" for k, g in l.groupby("role")})
for role, y in Y.groupby("role"):
    t = rank_groups(y.rookie_signature, 3, labels=["low", "mid", "high"]); print("\n", role, len(y), "rookie pressure by third of rookie in-game Bend Signature", y.groupby(t, observed=True).rookie_press.mean().round(3).to_dict())

# ---- edge boards: rank match with NFL pressure, and a direct test of the gain over draft order
rho = lambda a, b: np.corrcoef(rankdata(a), rankdata(b))[0, 1]
E = C[(C.role == "Edge") & C.bend_signature.notna()].copy(); E["draft_order"] = -E.pick; G = [g for _, g in E.groupby("draft_year")]; rows = []
for out in ["press", "proe"]:
    for v in ["draft_order", "drill_burst", "hoop_g", "bend_signature"]:
        k = [rho(g[v], g[out]) for g in G]; rows.append(dict(outcome=out, list=v, **{str(y): x for y, x in zip([2023, 2024, 2025], k)}, average=np.mean(k)))
    gap = rows[-1]["average"] - rows[-4]["average"]; sw = []
    for _ in range(2000):   # randomly exchange each player's two ranks
        z = []
        for g in G:
            a, b, o = rankdata(g.draft_order), rankdata(g.bend_signature), rankdata(g[out]); m = rng.random(len(g)) < .5; z.append(rho(np.where(m, b, a), o) - rho(np.where(m, a, b), o))
        sw.append(np.mean(z))
    rows[-1]["gain_over_draft"], rows[-1]["p_gain"] = gap, np.mean(np.abs(sw) >= abs(gap))
B = pd.DataFrame(rows); B.to_csv(f"{TAB}/t_r10_edge_boards.csv", index=False); print("\nEdge lists vs NFL pressure\n", B.round(2).to_string(index=False))

# ---- 2021: high Bend, low pressure (edge)
if os.path.exists(f"{TAB}/e_players_2021.csv"):
    V = pd.read_csv(f"{TAB}/e_players_2021.csv"); V = V[V.role == "Edge"]
    h = V[(V.bend >= cut_point(V.bend, 2, 3)) & (V.press < V.press.median())].sort_values("bend", ascending=False)
    h.to_csv(f"{TAB}/t_r10_high_bend_low_pressure_2021.csv", index=False); print("\n2021 edge, top-third Bend, below-median pressure:", ", ".join(h.displayName))
    # the Verse-for-Garrett example: Verse by season (his rushes) and Garrett in 2021, against the red box of Figure 5
    z = r[r.nfl_id == C.index[C.display_name == "Jared Verse"][0]].groupby("season").agg(rushes=("pressure", "size"), press=("pressure", "mean"), bend=("bend_idx", "mean")).reset_index().assign(player="Jared Verse")
    m = V[V.displayName == "Myles Garrett"][["rushes", "press", "bend"]].assign(season=2021, player="Myles Garrett"); z = pd.concat([z, m])
    z["in_red_box"] = (z.bend <= cut_point(V.bend, 1, 3)) & (z.press > V.press.median()); z.to_csv(f"{TAB}/t_r14_verse_garrett.csv", index=False); print("\nVerse and Garrett\n", z.round(3).to_string(index=False))
