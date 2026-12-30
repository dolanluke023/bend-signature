"""Run the whole pipeline in order (s09 comes before the figures: s15 reads the tiers it writes; about 15 minutes on 4 cores; step 1 reads ~2 GB of tracking once)."""
import runpy, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); os.chdir(HERE)
for s in ["s01_build_game", "s02_build_combine", "s03_context", "s04_validate", "s05_opponent", "s06_rankings",
          "s07_combine_link", "s10_forecast_value", "s11_elite_2021", "s12_boards", "s09_tables", "s08_figures", "s13_movement", "s14_figures_v2", "s15_chop_story", "s16_round8b", "s17_uncertainty", "s18_top_bends"]:
    if s == "s11_elite_2021":
        import importlib.util
        sys.path.insert(0, HERE); from s11_elite_2021 import B23
        if not os.path.exists(os.path.join(B23, "pffScoutingData.csv")):
            print("skip s11: Big Data Bowl 2023 data not found (add it as a Kaggle input or set BDB2023_DIR)"); continue
    t = time.time(); print(f"\n=== {s} ===", flush=True)
    runpy.run_path(f"{HERE}/{s}.py", run_name="__main__")
    print(f"--- {s} done in {time.time() - t:.0f}s", flush=True)
