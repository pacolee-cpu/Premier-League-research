# What makes a good defender?

**Three defenders. 44 interceptions each.** A City fan might give Joško Gvardiol extra credit. If City have the ball most of the time, how many chances does he even get to intercept a pass?

| Premier League, 2024/25 | Interceptions | Minutes | Club possession | Per 90 | At 50% possession* |
|---|---:|---:|---:|---:|---:|
| Vitalii Mykolenko · Everton | 44 | 3,084 | 40.6% | **1.28** | 1.08 |
| Daniel Muñoz · Crystal Palace | 44 | 3,233 | 42.6% | 1.22 | 1.07 |
| Joško Gvardiol · Manchester City | 44 | 3,279 | 61.6% | 1.21 | **1.57** |

\* A quick thought experiment. Multiply the per-90 rate by 50 divided by the other team's share of possession, in percent. That assumes defensive chances track time without the ball. It can't tell us how often a pass actually came near Gvardiol.

**The ranking flips. Does that help predict next season?** Gvardiol did finish first of the three in 2025/26, but he and Muñoz were less than 0.01 interceptions per 90 apart. In the five-season test, removing club possession from the model changed the average interception error by only −0.0003 per 90.

[Open the notebook with saved results](scouting.ipynb) · [See all the curves](#the-curves) · [Read the methods](METHODS.md)

For the interactive version, download [defender-lab.html](defender-lab.html) and open it in a browser. It works offline. Pick any of 71 defenders from the final test and see what moved each prediction.

## Five things a scout might ask

How often will a defender win the ball in the air? What about on the ground? How many interceptions, tackles won and clearances will he record per 90 minutes?

These are separate questions. A busy evening clearing crosses might say a lot about the team in front of a defender. One overall rating would hide that.

The archive covers 11 Premier League seasons. The test goes forward one season at a time, from 2021/22 to 2025/26. Each row below uses the same **352 scored player-seasons from 157 defenders**. Lower numbers mean smaller average misses.

| Next-season outcome | Repeat last season | Recorded history | Blend | Linear | EBM | iEBM-style |
|---|---:|---:|---:|---:|---:|---:|
| Aerial win rate, percentage points | 7.390 | 6.144 | **5.888** | 5.994 | 6.128 | 7.518 |
| Ground win rate, percentage points | 5.897 | 5.102 | **4.870** | 5.131 | 5.183 | 5.683 |
| Interceptions / 90 | 0.282 | 0.325 | 0.320 | **0.247** | 0.249 | 0.300 |
| Tackles won / 90 | 0.2731 | 0.2726 | 0.2599 | 0.2427 | **0.2425** | 0.2861 |
| Clearances / 90 | **0.691** | 0.784 | 0.772 | 0.830 | 0.723 | 1.097 |

**A simple rule won both duel tests.** Give each player 50 extra duels at the training group’s average win rate. That moves a short record more than a long one. For the three counts the blend adds 900 average minutes. On tackles the difference between linear regression and EBM is tiny. With a tougher playing-time cutoff, they swap places.

## Which information helped?

Here’s one way to check. Take away a group of clues, train the EBM again and see if it does worse on the same players.

![Change in average error after dropping a feature group](figures/clues.png)

Dropping aerial history raised the error on aerial wins by **9.4%**. Dropping height and weight together actually lowered it by **1.5%** in this sample. That second change is small compared with the variation across player samples.

The odd one out was **clearances**. Removing the context group hurt more than removing the player's own clearance record. The group includes the season, passes per 90 and team possession. The year alone accounted for a large change when removed. Giving all the credit to possession would be a mistake.

## The curves

An Explainable Boosting Machine (EBM) starts with a number and makes a series of small adjustments. Each curve shows the total adjustment learned for one clue. The shading shows how much the fitted curve moved when whole players were resampled 1,000 times.

![Six examples of individual feature contributions](figures/examples.png)

The height curve slopes up for aerial wins. Why did the model barely miss height when it was gone? The original fit gave some credit to height. In a new fit, a player's past results could do some of the same work. That distinction between **what a model uses** and **what it needs** is the most interesting part of this test.

Each link opens a sheet of 24 curves from the model used to forecast 2025/26. Both tree models are small teaching implementations. The averaged version was inspired by the iEBM paper.

| Outcome | EBM | iEBM-style |
|---|---|---|
| Aerial win rate | [24 curves](figures/ebm_air.png) | [24 curves](figures/averaged_air.png) |
| Ground win rate | [24 curves](figures/ebm_ground.png) | [24 curves](figures/averaged_ground.png) |
| Interceptions | [24 curves](figures/ebm_interceptions.png) | [24 curves](figures/averaged_interceptions.png) |
| Tackles won | [24 curves](figures/ebm_tackles.png) | [24 curves](figures/averaged_tackles.png) |
| Clearances | [24 curves](figures/ebm_clearances.png) | [24 curves](figures/averaged_clearances.png) |

## Where the forecast went wrong

For 2025/26 the EBM gave Gvardiol **54.6%** in aerial duels. He won **54.7%**. On ground duels the same model predicted **58.7%**, and he won **52.9%**. Looking only at the first result would make the model look better than it was.

A useful video check for the next City game would be to mark ten crosses and record who was at the far post. Which crosses produced a duel? Which never reached a striker because the defender was already in the right spot? Those missing contests are exactly what a win percentage leaves out.

## Limits and credits

Each scored defender needed 900 minutes and 20 of each type of duel in consecutive seasons. Of 574 eligible forecasts per outcome, 222 could not be scored. The results say little about newcomers or players who left the league. Counts reflect opportunity and tactics. Duels can happen anywhere on the pitch. The numbers do not establish the effect of signing a player.

The starting question came from a Manchester City fan’s interest in judging defenders fairly. A family mentor suggested player profiles and explainable boosting. This guided analysis used OpenAI’s ChatGPT to prepare the data, implement and run the experiments, and draft the notebook, text, figures and interactive page. The [source archive](https://github.com/imadeddine-belkat/Premier-League-Stats/tree/0bca8fa5bf4b6b75ce14ace40b4bab34043e40c5/pl_stats) is an unofficial compilation of league data.

[Reproduce the results and check references](METHODS.md) · [Forecasts](results/predictions.csv) · [Errors by season](results/scores.csv) · [Feature tests](results/information.csv)
