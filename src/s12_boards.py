"""Step 12. The NFL's board vs the GM's board.

The NFL's board = actual draft order (the board teams acted on). The GM's board = the same players re-sorted by
the average of two percentiles: draft order and the Combine-only Bend Signature (equal weights, nothing fitted),
so it uses only information a GM had on draft day. Players: the 59 DL with Combine tracking and 100+ NFL rushes;
undrafted players sit after pick 259.
Hit = above-median NFL opponent-adjusted pressure (pressure over expected) within edge / interior.
Outputs: outputs/tables/b_boards.csv (one row per player, both ranks), b_hit_rates.csv, b_rounds.csv
"""
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from common import TAB

c = pd.read_csv(f"{TAB}/c_players.csv")
c["hit"] = (c.nfl_proe_pct > 50).astype(int)
c["draft_pct"] = 1 - c.pick.rank(pct=True)            # earlier pick = higher
c["bs_pct"] = c.bend_signature.rank(pct=True)
c["gm_score"] = (c.draft_pct + c.bs_pct) / 2
c["nfl_rank"] = c.pick.rank(method="first").astype(int)
c["gm_rank"] = c.gm_score.rank(ascending=False, method="first").astype(int)
c["bs_rank"] = c.bend_signature.rank(ascending=False, method="first").astype(int)
c[["display_name", "role", "draft_year", "pick", "bend_signature", "nfl_proe_pct", "proe", "hit", "nfl_rank", "gm_rank", "bs_rank"]] \
    .sort_values("gm_rank").to_csv(f"{TAB}/b_boards.csv", index=False)

rows = []
for k in [10, 15, 20]:
    for name, col in [("NFL board (draft order)", "nfl_rank"), ("GM board (draft + Bend Signature)", "gm_rank"), ("Bend Signature only", "bs_rank")]:
        t = c[c[col] <= k]
        rows.append(dict(board=name, top_k=k, hits=int(t.hit.sum()), hit_rate=t.hit.mean(), median_pick=t.pick.median()))
H = pd.DataFrame(rows)
rng = np.random.default_rng(2027); bs = []
for _ in range(2000):
    s = c.sample(len(c), replace=True, random_state=int(rng.integers(1e9)))
    bs.append([spearmanr(-s.pick, s.proe).statistic, spearmanr(s.gm_score, s.proe).statistic])
bs = np.array(bs)
H.attrs = {}
rho = pd.DataFrame(dict(board=["NFL board (draft order)", "GM board (draft + Bend Signature)"],
                        rho=[spearmanr(-c.pick, c.proe).statistic, spearmanr(c.gm_score, c.proe).statistic],
                        lo=np.percentile(bs, 2.5, 0), hi=np.percentile(bs, 97.5, 0)))
rho["p_gm_better"] = (bs[:, 1] > bs[:, 0]).mean()
H.to_csv(f"{TAB}/b_hit_rates.csv", index=False); rho.to_csv(f"{TAB}/b_rho.csv", index=False)
# within draft-round buckets: does a high Bend Signature separate hits from misses at the same draft cost?
c["rounds"] = pd.cut(c.pick, [0, 64, 140, 300], labels=["Rounds 1-2", "Rounds 3-4", "Round 5+ / UDFA"])
c["bs_half"] = np.where(c.bend_signature > c.bend_signature.median(), "High Bend Signature", "Low Bend Signature")
R = c.groupby(["rounds", "bs_half"], observed=True).agg(players=("hit", "size"), hit_rate=("hit", "mean")).reset_index()
R.to_csv(f"{TAB}/b_rounds.csv", index=False)
print(H.round(2).to_string(index=False)); print(rho.round(3)); print(R.round(2))
