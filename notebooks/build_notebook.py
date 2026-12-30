import nbformat as nbf, re, os
R = "/home/user/repo"
nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s)); code = lambda s: C.append(nbf.v4.new_code_cell(s))
md("""# Pressure Makes Diamonds: Predicting NFL Pressure with the Bend Signature
Public notebook for our NFL Big Data Bowl 2027 entry (DL pass rush). It writes every script of the pipeline to
`/kaggle/working/src`, runs them in order, and shows the figures and tables used in the write-up.

**In NFL games.** *Bend Index* grades one turn = strongest turning force held in one direction for 0.5 s (snap to 2.0 s) x speed through it. *Burst* = speed 1.0 s after the snap (some model controls use yards in the first 1.0 s).

**At the NFL Combine.** *Bend Index* = the same math on his best turn in Run the Hoop. *Hoop Bend G* (the turn part of Bend Signature) = the turning force alone, held for the same 0.5 s. *Drill Burst* (drill counterpart of Burst) = speed 1.0 s after
first motion, averaged over the position drills a player ran. 

**Bend Signature** = one metric, the turn and the first step together, averaged equally as z-scores. The *NFL Combine score* reads them in the drills (Hoop Bend G, Drill Burst); the *in-game score* reads the same two measurements on every NFL rush.

**Elite** = a player in the top third of his position in Bend Signature.

Inputs: the 2027 competition data and Pro Football Reference team pressure rates
via nflverse (downloaded in step 3, so Internet must be on). The league-wide 2021 replication\n(step `s11`) also needs the Big Data Bowl 2023 competition data attached as an input.""")
SETUP = r'''# SETUP: finds the data, checks the internet, and stops right here if anything is missing
import os, sys, glob, time, shutil, subprocess, urllib.request
IN, WORK = '/kaggle/input', '/kaggle/working'
SRC, FIGS, TABS = f'{WORK}/src', f'{WORK}/outputs/figures', f'{WORK}/outputs/tables'
shutil.rmtree(f'{WORK}/outputs', ignore_errors=True)      # start clean, so an old figure can never hide a failed step
os.makedirs(SRC, exist_ok=True); os.makedirs(f'{WORK}/data/raw', exist_ok=True); os.chdir(SRC)

csvs = glob.glob(IN + '/**/*.csv', recursive=True)
d23 = [os.path.dirname(f) for f in csvs if f.endswith('/pffScoutingData.csv')]      # Big Data Bowl 2023 folder
missing = []
for n in ['players', 'games', 'player_play', 'combine_results', 'combine_tracking',
          'game_tracking_2023', 'game_tracking_2024', 'game_tracking_2025']:
    hit = [f for f in csvs if os.path.basename(f) == n + '.csv' and os.path.dirname(f) not in d23]
    link = f'{WORK}/data/raw/{n}.csv'
    if os.path.lexists(link): os.remove(link)
    if hit: os.symlink(hit[0], link)
    else: missing.append(n + '.csv')
os.environ['BDB_RAW_DIR'] = f'{WORK}/data/raw'
if d23: os.environ['BDB2023_DIR'] = d23[0]
try: urllib.request.urlopen('https://pypi.org', timeout=20); net = True
except Exception: net = False
if net: subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'adjustText', 'duckdb'], stderr=subprocess.DEVNULL)

print('2027 data:', 'OK' if not missing else f'MISSING {missing}')
print('2023 data:', 'OK' if d23 else 'MISSING (needed for Figure 5)')
print('Internet: ', 'OK' if net else 'OFF (turn it on under Session options)')
if missing or not d23 or not net: raise RuntimeError('NOT READY: fix the lines above, then run again.')
print('READY')

RESULTS = {}
def run(step):
    """Run one step, show what it printed, and remember whether it worked."""
    t = time.time()
    p = subprocess.run([sys.executable, f'{step}.py'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace')
    ok = p.returncode == 0; RESULTS[step] = ok
    print('\n'.join(l for l in p.stdout.splitlines() if not ok or 'warn' not in l.lower()))
    print(f"{'DONE' if ok else '*** FAILED ***'}  {step}  ({time.time() - t:.0f} s)")
'''
CHECK = r'''FIG_FILES = ['fig1_same_turn.png', 'fig2_chop_live.gif', 'fig3_combine_to_pressure.png', 'fig4_games_to_pressure.png', 'fig5_league_2021.png',
             'fig6_the_decision.png', 'fig7_evaluate_early.png', 'fig8_every_line.png', 'fig9_edge_boards.png']
have = [os.path.exists(f'{FIGS}/{f}') for f in FIG_FILES]
bad = [s for s in STEPS if not RESULTS.get(s)]
tables = os.path.exists(f'{TABS}/writeup_tables.md')
print(f'Steps that worked:  {len(STEPS) - len(bad)} of {len(STEPS)}' + (f'   FAILED: {", ".join(bad)}' if bad else ''))
print(f'Figures made:       {sum(have)} of 9' + ('' if all(have) else '   MISSING: ' + ', '.join(f'Figure {i + 1}' for i, h in enumerate(have) if not h)))
print(f'Tables made:        {"yes" if tables else "NO"}')
print()
print('ALL GOOD: every step ran and all 9 figures are here.' if not bad and all(have) and tables else
      '*** SOMETHING FAILED ***  Search this page for "*** FAILED ***" and copy the error printed just above it.')
'''
md("## Setup\nAttach two inputs (NFL Big Data Bowl 2027 and NFL Big Data Bowl 2023) and turn Internet on. This cell should end with **READY**.")
code(SETUP)
STEPS = re.findall(r'"(s\d\d_\w+)"', re.search(r"for s in \[(.*?)\]", open(f"{R}/src/run_all.py").read(), re.S).group(1))   # same order as run_all.py
code("STEPS = " + repr(STEPS))
for f in ["common"] + STEPS:
    src = open(f"{R}/src/{f}.py").read()
    doc = re.match(r'"""(.*?)"""', src, re.S)
    md(f"## `{f}.py`\n" + (doc.group(1).strip() if doc else ""))
    code(f"%%writefile {f}.py\n" + src)
    if f != "common":
        code(f'run("{f}")')
md("## Figures\nThe nine figures in the write-up, in order.")
code("""import base64
from IPython.display import HTML, Image, Markdown, display
for i in range(1, 10):
    f = next((g for g in sorted(glob.glob(f'{FIGS}/fig{i}_*')) if g.endswith(('.png', '.gif')) and 'still' not in g and 'chop.png' not in g), None)
    display(Markdown(f'**Figure {i}**' if f else f'**Figure {i} is MISSING**'))
    if f and f.endswith('.gif'):      # Kaggle's saved page does not show Image(gif), so the animation goes in as HTML, with its last frame under it
        gif = base64.b64encode(open(f, 'rb').read()).decode()
        display(HTML(f'<img src="data:image/gif;base64,{gif}" alt="Figure {i}, animated" style="max-width:100%">'))
        still = f.replace('.gif', '_still.png')
        if os.path.exists(still): display(Markdown('*Last frame:*'), Image(still, width=480))
    elif f: display(Image(f))""")
md("## Tables")
code("t = f'{TABS}/writeup_tables.md'\ndisplay(Markdown(open(t).read() if os.path.exists(t) else '**The tables are MISSING**'))")
md("## Final check\nThe last line below should say **ALL GOOD**.")
code(CHECK)
nb["cells"] = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, f"{R}/notebooks/bend_index_kaggle.ipynb"); print(len(C), "cells")
