# Pressure Makes Diamonds: Predicting NFL Pressure with Bend Signature

*Luke Dolan and Matt Scandone*

**THE PURPOSE: finding the defensive linemen who will generate the most NFL pressure by evaluating their NFL Combine Bend Signature.**

**Are we viewing the NFL Combine correctly?** Every year, more than 300 players are judged on the same stage over four days of workouts. Teams watch how they move and try to tell who will bring success. But how do we truly find the cream of the crop? **How should a team use the NFL Combine so it has the biggest impact on finding the best players?**

**Why pressure?** More pressure makes a better defense, and a better defense makes a better team.

**The drills.** Two movements stood out:

* **The turn,** from **Run the Hoop**, where a player sprints around hoops on the ground.
* **The first step,** from all of his position drills: mainly pass rush, run and club, four-bag agility, body control, front start wave and Run the Hoop.

**The two metrics.** From these drills we created:

* **Bend Signature** is our main metric. It grades a **player**: how hard he turns and how fast his first step is. That is what it takes to get around a blocker. The top third of a position is **elite**.
* **Bend Index** grades **one turn**: how hard he turns and how fast he moves through it.

**How they fit together.** Both start with the same turning force, but neither is part of the other's formula:

* **Bend Signature** = turning force averaged with his **first step**.
* **Bend Index** = turning force times his **speed through the turn**.

In games, they rank players almost the same (rank correlation 0.96 edge, 0.95 interior).

**The finding: a higher Bend Signature goes with higher pressure.**

* **Edge rushers** who were elite at the NFL Combine create pressure on **12.2%** of their NFL rushes. The bottom third: 9.2%.
* **Interior defensive linemen** who were elite create pressure on **7.8%**. The bottom third: 5.6%.

How we found it:

## Measuring bend

**Players wear tracking chips at the NFL Combine and in real games.** They record location 10 times a second, so we can compare a drill rep and a live NFL rep apples to apples.

**Bend Signature** has two parts, measured the same way everywhere:

* **The turn:** the strongest turning force (speed² ÷ turn radius) held in one direction for half a second. At the NFL Combine: **Hoop Bend G**. In games: every rush, within 2 seconds of the snap.
* **The first step, or Burst:** speed after one second. At the NFL Combine: **Drill Burst**. In games: from the snap.

Average the two equally (as z-scores) for his Bend Signature. Only the place changes: NFL Combine drills are run on air, against nobody; **in-game** means a live rep against a live opponent.

**Bend Index** grades his best turn: in Run the Hoop at the NFL Combine, and on each rush in games.

STRAIN (Nguyen et al., 2024) measures how fast a rusher closes on the quarterback; we measure how he bends.

![Figure 1](outputs/figures/fig1_same_turn.png)

**Figure 1. The hoop turn is the game turn without a blocker.** In 2023, Lukas Van Ness was the 3rd edge rusher drafted (pick 13) and Byron Young the 13th (pick 77). Yet Young has the higher Bend Signature in both places, and the higher pressure rate. Chop Robinson is first in both Bend Signatures and second in pressure.

![Figure 2](outputs/figures/fig2_chop_live.gif)

**Figure 2. Bend first, pressure second.** Run the Hoop holds three turns, so one rep has three Bend Indexes: 15.6, 15.7 and 26.3. We score the best. Robinson then makes that turn around Jets tackle Armand Membou: 19.9, and the pressure follows.

**Data.** 27,222 regular-season pass rushes (2023–2025) by 98 defensive linemen from the 2023–2025 NFL Combines. 9.9% ended in a pressure: a hurry, hit or sack. Player rankings need 100+ rushes.

## 1. The NFL Combine: The Foreshadowing

**The clue was there early.** We split 59 defensive linemen into thirds by their NFL Combine drills, then compared their NFL pressure rates. Had teams picked up on Bend Signature in the drills, they would have known who to look at.

![Figure 3](outputs/figures/fig3_combine_to_pressure.png)

**Figure 3. What it tells you: defensive linemen with an elite Bend Signature at the NFL Combine create more NFL pressure.** Players are sorted by their **NFL Combine** score, about ten per bar. On the edge, the two together work best.\* In resampling, the elite third beats the low third 99% of the time.

\* For interior linemen, the turn matters most.

**Why both parts?** If a rusher only gets upfield, the quarterback steps up in the pocket. If he only turns, he gets no depth, and the quarterback sits in the pocket all day. Doing both collapses the pocket.

**The movement carries over.** Players with a higher Bend Signature at the NFL Combine tend to keep a higher one in live reps (rank correlation 0.37 for edge, 0.30 for interior).

## 2. Game Day: The Verification

**Then we scored their real NFL rushes,** and the same was true: a higher in-game Bend Signature goes with more pressure (rank correlation 0.53 for edge, 0.44 for interior).

![Figure 4](outputs/figures/fig4_games_to_pressure.png)

**Figure 4. What it tells you: looking only at in-game reps, the story matches the NFL Combine.** On the edge, pressure climbs with every third: 8.4%, 10.9%, 12.6%. For interior linemen\*, the lowest third is also last (5.3%), and the top two sit close together (7.5% middle, 7.1% elite).

**A player's best bends bring the most pressure.** We grade single rushes with Bend Index. On their best bends (the top 20% of rushes), edge rushers create pressure **20%** of the time, against 9% on their other rushes. For interior linemen, it is **12%** against 5%. Situation, alignment and opponent do not explain it away: strong evidence that the bend itself matters.

\* Interior linemen's jobs are a little different and more tied to the run. On obvious passing downs (2nd-and-10 or 3rd-and-5, or longer), their pressure climbs with every third: 6.2%, 8.7%, 9.0%.

## 3. The History: The Most Elite Pass Rushers in Football Bend

**Proven stars win with the same movement.** They came before our NFL Combine data. But section 2 showed that in-game bend goes with pressure, so we ran the same code on 183 rushers' games from 2021. Every point is a player's in-game **Bend Index**, averaged over his rushes.

![Figure 5](outputs/figures/fig5_league_2021.png)

**Figure 5. What it tells you: the league's stars have a high Bend Index.** T.J. Watt, Von Miller and Myles Garrett are in the top 3% of edge Bend Index; Aaron Donald is in the interior top 5%.

**Hidden gems?** Nine edge rushers paired a high Bend Index with lower pressure (yellow box). Three of them broke out the next season: Haason Reddick had 16 sacks, Alex Highsmith 14.5 and Josh Uche 11.5.

**Regression candidates?** Seven were the opposite (red box). Three of them fell the next season: Jadeveon Clowney from 9 sacks to 2, Jonathan Greenard 8 to 1.5, Tyus Bowser 7 to 2 (the last two missed half the season).

## 4. The Decision: Pick Players with a High Bend Signature

**Back to the NFL Combine.** What if a team had picked by Bend Signature?

![Figure 6](outputs/figures/fig6_the_decision.png)

**Figure 6. What it tells you: pick an elite Bend Signature at the NFL Combine, and about half the time you get a top pressure rusher.** "Top" means top third in NFL pressure rate at his position. On the edge, five of 10 elite players got there, against two of the lowest 10. For interior linemen, six against one. Small groups, but both climb in order.

**What it is worth.** Over 300 rushes, about a season, elite edge rushers create about **nine more pressures** than the lowest third.

**They help right away.** As rookies, elite edge rushers had a 12% pressure rate; the lowest third, 8%.

## 5. The Trust: Bend Signature Is Reliable Faster Than Pressure Rate

**Some players have limited reps.** Picture a prospect who is hurt for two years, then has one short, dominant stretch. To compare him with players who have plenty of reps, start with Bend Signature. A GM with college tracking could read his in-game Bend Signature, then check it against his NFL Combine score. (Tested on NFL rushes only.)

![Figure 7](outputs/figures/fig7_evaluate_early.png)

**Figure 7. What it tells you: you can trust Bend Signature much sooner.** For an edge rusher, it is 70% reliable after about **56 rushes**, three games for a starter. His pressure rate needs 272, most of a season. For interior linemen, it is 112 against 367.

**It also points to what comes next.** From only 50 rushes, an edge rusher's Bend Signature was a better guide to the pressure rate on his other rushes than his own pressure rate (rank correlation 0.63 against 0.47). For interior linemen, the two tied (both 0.32). With more rushes, pressure rate catches up.

## 6. The Opposition: Bend Signature Performs Against the Best of the Best

![Figure 8](outputs/figures/fig8_every_line.png)

**Figure 8. What it tells you: a high Bend Signature holds up no matter the opponent.** Players who were elite at the NFL Combine create more pressure than everyone else against good, average and bad lines. They match or beat their position's average (dashed line) every time.

## 7. The Re-Rank: The 2023, 2024 and 2025 Edge Classes by Bend Signature

![Figure 9](outputs/figures/fig9_edge_boards.png)

**Figure 9. What it tells you: on average, a higher Bend Signature went with a higher pressure rate.** We re-ranked each class by Bend Signature, next to where they were drafted. Across the three classes, our order matched NFL pressure better than draft order did (average rank correlation 0.53 against 0.27).

\* **Will Anderson** did not run Run the Hoop, so he has no NFL Combine Bend Signature. His in-game one is 2nd of our 33 edge rushers.

**Case study: the 2024 class.** Chop Robinson, the 21st pick, tops our list. Jalyx Hunt (pick 94), Javon Solomon (168) and Cedric Johnson (214) also make our top six, with pressure rates of 14.3%, 13.2% and 15.0%. The average edge rusher's is 10.6%. That highly suggests they were worth a higher pick.

**Where it misses.** Draft order did better in 2024 (0.71 against 0.53), mostly because of Jared Verse\*\*: pick 19, but 8th of 11 on our list. Without him, the two are about even (0.67 and 0.66). In 2023, Robert Beal tops our list on only 125 rushes.

\*\* This raised a question: see **Verse for Garrett** below.

## Future analysis

**The best overall defensive linemen.** Join this project with a run-game evaluation.

**Can bend be developed?** After year one, in-game Bend Signature rose for 7 of 15 edge rushers. Run the Hoop could train and track it without a live rep.

**Verse for Garrett.** In 2026 the Rams traded Verse for Myles Garrett. Maybe they saw what Figures 5 and 9 show. His rookie year (2024: Bend Index 5.9, pressure 17%) lands in Figure 5's red box. In 2025 his pressure fell to 14%. Garrett sits near the top (2021: Bend Index 10.0, pressure 24%).

## Assumptions and limitations

* **Small NFL Combine sample:** 59 linemen, most with one Run the Hoop rep, all with 100+ NFL rushes.
* **Evidence, not proof:** a weak block can allow both the bend and the pressure.
* **Our choices:** half a second, 2 seconds, the top third. Line quality is a team's season ranking.
* **Interior, season to season:** last season's pressure rate is the better guide to next season's.
* **2021 is games only:** weeks 1–8, PFF pressures, no NFL Combine tracking.

## References

* Nguyen, Q., Yurko, R., & Matthews, G. J. (2024). Here comes the STRAIN: Analyzing defensive pass rush in American football with player tracking data. *The American Statistician, 78*(2), 199–208.
* NFL Big Data Bowl 2027 and 2023 data (Kaggle); 2023 includes PFF.
* nflverse: sacks, games and Pro Football Reference team pressure.

## Code

[Public Kaggle notebook](https://www.kaggle.com/code/lukedolan23/pressure-makes-diamonds-bend-signature) and [GitHub repository](https://github.com/dolanluke023/bend-signature).
