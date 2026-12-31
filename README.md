# Pressure Makes Diamonds: Predicting NFL Pressure with Bend Signature (NFL Big Data Bowl 2027)

Measuring **how defensive linemen turn under speed**, using one definition for both the NFL Combine (Zebra, 10 Hz)
and NFL games (Next Gen Stats, 10 Hz). Players with an elite Bend Signature (top third of their position)
at the NFL Combine create more NFL pressure, against good, average and bad offensive lines.

* **Write-up:** [`WRITEUP.md`](WRITEUP.md) (Kaggle submission text, 9 figures, under the 10 limit)
* **Kaggle notebook:** [public version on Kaggle](https://www.kaggle.com/code/lukedolan23/pressure-makes-diamonds-bend-signature) (source: [`notebooks/bend_index_kaggle.ipynb`](notebooks/bend_index_kaggle.ipynb))

## Metrics
| Metric | Source | Definition |
|---|---|---|
| Bend Index | one turn (every game rush, or the best turn in Run the Hoop) | max lateral acceleration held one direction for 0.5 s (snap to 2.0 s in games) x speed during it |
| Burst | game rush | first step: speed 1.0 s after the snap (`speed_1s`); some model controls use yards in the first 1.0 s (`burst`) |
| Elite | player | top third of his position in Bend Signature (at the NFL Combine, or in games when we say in-game) |
| Top bend | game rush | Bend Index in the top 20% of that role's rushes (edge 9.14+, interior 5.30+) |
| Hoop Bend G | NFL Combine | the turn part of Bend Signature: turning force held one direction for 0.5 s in Run the Hoop (best rep) |
| Drill Burst | NFL Combine | drill counterpart of Burst: speed 1.0 s after first motion, z within each DL position drill, averaged over the drills run |
| **Bend Signature** | both | one metric, the turn and the first step together (mean of z-scores). NFL Combine score = Hoop Bend G + Drill Burst; in-game score = the same two measurements (held turning force, speed after 1.0 s) averaged over a player's rushes |

## Reproduce
```bash
pip install -r requirements.txt
# put the competition CSVs in data/raw/ (or set BDB_RAW_DIR); game_tracking_2025.csv may sit in data/raw/ or its parent
python src/run_all.py        # ~10 min on 4 cores; writes outputs/tables and outputs/figures
```
On Kaggle the notebook's first cell finds the data wherever it is attached and checks that internet is on.
Step 9 also needs the [Big Data Bowl 2023 data](https://www.kaggle.com/competitions/nfl-big-data-bowl-2023/data) (2021 weeks 1-8 tracking + PFF scouting):
add it as a Kaggle input (`/kaggle/input/nfl-big-data-bowl-2023`), put it in `data/bdb2023/`, or set `BDB2023_DIR`. If it is missing, step 9 is skipped.
External data: team pass-protection quality comes from Pro Football Reference advanced passing via
[nflverse](https://github.com/nflverse/nflverse-data/releases/tag/pfr_advstats); a copy is in `data/external/`.

The raw competition data, the row-level tables and the player tables that carry NFL Combine measurements or PFF charting are not in this repository. Download the data from Kaggle; the pipeline rebuilds them.

## Pipeline (`src/`)
| Step | File | Output |
|---|---|---|
| 1 | `s01_build_game.py` | one row per DL pass rush with Burst, Bend Index and its parts (`rush_plays.parquet`) |
| 2 | `s02_build_combine.py` | one row per NFL Combine rep and per player (`combine_reps.parquet`, `combine_players.csv`) |
| 3 | `s03_context.py` | situation + opponent pass protection per rush (`rushes.parquet`) |
| 4 | `s04_validate.py` | spread, within/between-player models, timing checks, dose-response, reliability, grouped CV (`v_*.csv`) |
| 5 | `s05_opponent.py` | expected pressure, Bend x opponent tier, player splits (`o_*.csv`) |
| 6 | `s06_rankings.py` | edge / interior rankings with CIs, early-signal test (`r_*.csv`) |
| 7 | `s07_combine_link.py` | Bend Signature vs NFL outcomes beyond draft slot (`c_*.csv`) |
| 8 | `s10_forecast_value.py` | future-pressure forecast + tie-breaker, value of +1 SD, EPS, NFL Combine measure comparison (`f_*.csv`) |
| 9 | `s11_elite_2021.py` | league-wide replication on 2021 (Big Data Bowl 2023 data): same Bend/Burst code, elite veterans, comps (`e_*.csv`) |
| 10 | `s12_boards.py` | the NFL's board (draft order) vs the GM's board (draft order + Bend Signature): hit rates (`b_*.csv`) |
| 11 | `s08_figures.py` | Figure 5 (2021 league) + supplementary figS1-S3 and figS5 |
| 12 | `s13_movement.py` | supplementary figS6 (field-aligned hoop vs game paths) and figS7 (race GIF: Chop vs Tavius Robinson) |
| 13 | `s15_chop_story.py` | Figure 1 (hoop turn and game turn in the TV view), Figure 2 (Chop Robinson live, GIF/MP4), deck figure Chop vs Latu (fig10) |
| 14 | `s14_figures_v2.py` | supplementary figS4 (one SD), figS8 (dose curve), figS9 (reliability curves), figS10 (every NFL Combine measure ranked), figS11 (GM board: draft slot + Bend Signature) |
| 15 | `s16_round8b.py` | Figures 3-4 and 6-9: NFL Combine measurements vs NFL pressure, in-game Bend Signature, who became a top pressure rusher by NFL Combine score, rushes needed for a reliable number, every line, edge lists |
| 16 | `s17_uncertainty.py` | bootstrap ranges and trend tests for Figures 3 and 5, Burst vs Bend at the NFL Combine and in games (`t_r9_*.csv`) |
| 17 | `s18_top_bends.py` | top-bend rates, NFL Combine link, rookie vs later seasons, edge lists with a direct test, 2021 high Bend / low pressure group (`t_r10_*.csv`) |
| 18 | `s09_tables.py` | supplementary GM tiers table with EPS per season (`writeup_tables.md`; not in the write-up) |

`common.py` holds paths, the shared smoothing (`kinematics`) and the held-turn definition (`held_turn`) used by
both the NFL Combine and game steps.

## Team
Luke Dolan and Matt Scandone

## Related work

* Burke, B. (2018). We created better pass-rusher and pass-blocker stats: How they work. ESPN.
* Pipping-Gamón, J., Gebauer, M., Lee, V., Watts, K., & Wyner, A. J. (2026). Opponent-adjusted evaluation of NFL pass protection and pass rush. arXiv:2604.01491.
* Next Gen Stats Analytics Team. Next Gen Stats: Introduction to pressure probability. NFL.com.
