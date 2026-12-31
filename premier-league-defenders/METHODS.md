# How to check the project

To follow the football question, start with [scouting.ipynb](scouting.ipynb). The first half below describes the data and the test. The technical details and reading list follow.

## Run it

Use Python 3.10 or newer in the unzipped folder. All data needed for the study are inside it. Reading the saved notebook or opening the HTML requires no installation.

```bash
python3 -m pip install -r requirements.txt
python3 season_test.py
python3 many_checks.py
python3 refits.py
python3 figures.py
python3 build_page.py
python3 check.py
```

The first analysis script runs the full and reduced models. The refits take longest. On a machine without multiprocessing, use `python3 refits.py --jobs 1`. A short test such as `--draws 10` overwrites the curve tables. Rerun with 1,000 draws before making the charts or running the final checks. The notebook is a saved exploration. Its cells can be run in order with a Python Jupyter kernel in this folder.

The recorded run used NumPy 2.3.5 and pandas 2.2.3 for analysis and Matplotlib 3.9.4 for figures. Different numerical libraries may change near-tied tree splits. The input snapshot and random seeds stay fixed.

## Data

- [defenders.csv](data/defenders.csv) covers 2015/16 to 2025/26. The year 2024 means 2024/25. It contains 2,280 player-seasons, 836 players and 1,939 rows with positive minutes. The league archive classifies them as defenders. It does not reliably separate full-backs from centre-backs.
- [teams.csv](data/teams.csv) contains 220 club-seasons. Possession is the arithmetic mean of available match percentages. The 2020/21 Spurs–Everton game (2128291) lacks both readings, so each club has 37 that season. All other club-seasons have 38. No imputation was used. Possession covers a whole team and season, including time the player was off the pitch.
- The [manifest](data/sources.csv) gives the paths and Git blob hashes for 11 defender tables, 220 squad files and 11 match files from [imadeddine-belkat’s Premier-League-Stats](https://github.com/imadeddine-belkat/Premier-League-Stats/tree/0bca8fa5bf4b6b75ce14ace40b4bab34043e40c5/pl_stats). The pinned revision is `0bca8fa5bf4b6b75ce14ace40b4bab34043e40c5`. Its README identifies the Premier League / PulseLive feeds. The two small input CSVs are derived extracts. The scripts start from these, so no scraping is required.

### Cleaning decisions

The joins used season, team ID and player ID. All 2,306 club records matched the roster. In 26 cases two clubs listed identical player totals for a season. These were checked and counted once. The club names stay in the extract but the team ID is blank. Such rows count in player histories and may serve as outcomes. They cannot supply the single-club possession feature. There is no estimate of how many minutes a player spent at either club.

Age is calculated at August 1 of the input season from the recorded birth date. Squad height and weight use centimetres and kilograms. The archive has no reliable measurement dates. Luke Shaw, for example, changes from 185 to 178 cm across two lists. No future season was used to fill a missing measurement. Revisions to the underlying archive remain possible.

The extract maps minutes to timePlayed, tackles to tacklesWon, passes to totalPasses and clearances to totalClearances. The two pairs of duel columns are total attempts and wins for aerial and ground contests. The win and loss counts were checked against attempts. The source often leaves zero actions blank. Those blanks are treated as zero in count columns on positive-minute rows. Counts for small substitute appearances could still be incomplete. The one 900-minute defender with a missing aerial win count lost all six of his aerial duels. Shots, tackles attempted and all duels combined are never substituted for tackles won.

## Who qualified?

At the end of each input season, retain players with at least 900 minutes, 20 aerial duels and 20 ground duels, a single team and all input features. Calculate history before this filter. For the next season's score, require the playing-time and both duel thresholds again, without requiring a team assignment or physical details. Join exactly one season ahead. A missing season is not a zero rate.

| Test | Earlier training rows | Input minutes OK | Both duel counts OK | One club | Predicted | Scored |
|---|---:|---:|---:|---:|---:|---:|
| 2021/22 | 378 | 118 | 117 | 117 | 109 | 70 |
| 2022/23 | 448 | 128 | 125 | 123 | 119 | 74 |
| 2023/24 | 522 | 128 | 124 | 121 | 119 | 69 |
| 2024/25 | 591 | 126 | 120 | 118 | 118 | 68 |
| 2025/26 | 659 | 116 | 109 | 109 | 109 | 71 |

All five outcomes use the same rows. Requiring enough aerial duels even for the interception test limits the players studied. Each scored player-season counts once. Returning players may have earlier seasons in the training set. This tests forecasting for familiar players. For a given season, training outcomes stop in the previous season. The outcome, future playing time and scoring eligibility are unavailable to the predictive models.

The stricter check uses 1,350 minutes and 30 of each duel type in both years. It leaves 251 scored rows from 123 players. It repeats the six forecast methods, not the curve or removal analyses. See [coverage](results/coverage.csv) and [MAE and RMSE](results/scores.csv).

## What was forecast?

For air and ground the outcome is 100 × wins / attempts. Errors are percentage points. For interceptions, tackles won and clearances it is 90 × actions / minutes. Errors are counts per 90. The 50% possession example at the start is only a way of comparing last season. The models predict the unadjusted next-season rates.

### The 24 inputs

| Group | Columns in the model |
|---|---|
| Size | height, weight |
| Age and experience | age, seasons, past_minutes |
| Playing time | minutes, starts |
| Context | possession, passes90, year |
| Aerial duels | air_rate, air_hist, air90, past_air_n |
| Ground duels | ground_rate, ground_hist, ground90, past_ground_n |
| Interceptions | interceptions_rate, interceptions_hist |
| Tackles | tackles_rate, tackles_hist |
| Clearances | clearances_rate, clearances_hist |

The suffix rate means the input season alone. Histories include that season and earlier positive-minute Premier League defender rows from 2015/16. Win rates pool wins and attempts. Per-90 histories pool actions and minutes. The 90 suffix on air, ground and passes counts input-season attempts or passes per 90. A season count includes every recorded season with minutes. A player's name, ID and club label are never predictors. Several inputs describe similar things. One can take over when another is removed.

## Six forecasting rules

1. **Last season** carries forward the most recent rate.
2. **All seasons** combines the recorded history as above.
3. **Blend** computes (exposure × historical rate + k × average) / (exposure + k). The average is the mean of that training fold's target values. The exposure is duel attempts or minutes. The fixed weights k are 50 attempts or 900 minutes. Nothing was optimized on test outcomes.
4. **Linear** fits least squares with an intercept and the same 24 columns.
5. **EBM** starts from a mean and cycles through one feature at a time. A two-leaf tree chooses the split that reduces squared error most, with at least 15 weighted observations per side. The split points come from at most 16 training bins, with midpoints between observed values. There are 55 rounds and a 0.04 step. Each of four submodels omits a different quarter of the training players, then the predictions are averaged. The folds use seed 17.
6. **iEBM-style** uses one frozen residual per round and averages centred, one-feature corrections. It uses 240 rounds, random partitions with up to six leaves, 75% row sampling, a step of one and the final factor of two on contributions. The random seed is 19. The update limits in outcome units are 100, 100, 20, 20 and 40. It fixes the intercept at the training mean instead of applying Algorithm 1 line 11. It uses a fixed training grid and a local partition rule. It is a teaching comparison inspired by the paper, not the authors’ implementation.

Both tree models learn separate responses. Sharing array operations saves time and never supplies the other four next-season results as features. The models have main effects only. All prediction methods respect a lower bound of zero. Percentages cannot exceed 100. Tree features beyond the training range fall in the nearest end bin. In particular, the next input season is always newer than past inputs. A linear fit can extrapolate that trend. A tree cannot.

## Three different questions about uncertainty

### 1. What did the fitted model use?

The [curve table](results/shapes.csv) describes the fit for 2025/26. For each feature the entire training sample has mean contribution zero. This makes the intercept and the 24 adjustments add up to the raw prediction. The [individual adjustment table](results/player_effects.csv) lists these terms for all 109 last-season forecasts. A column named height in this table contains an adjustment in the target units, not centimetres.

A resample draws 246 training players with replacement, keeping all of their input–outcome pairs. The code uses integer weights for copies. It fits both models again for every draw. Cut points, random partitions, internal folds, row selection and centring on the original 659 rows stay fixed. Duplicate rows receive the same internal selection decision. This isolates sensitivity to who is in the sample. The seed for 1,000 draws is 2601. Each plotted band is the middle 95% at that bin. Bar height indicates how many training rows entered the bin.

[Quartile comparisons](results/contrasts.csv) subtract the effect at the lower quartile from the effect at the upper quartile **within each refit**. For example the EBM aerial-win adjustment changes by +1.80 percentage points between 180 cm and 189 cm. The middle 95% across refits is +0.52 to +3.13. That contrast is a property of a fitted model. It does not say that making a defender taller would improve his win rate.

The envelopes are pointwise stability summaries. They do not use the iEBM theorem, provide verified coverage for an unknown population curve, cover all bins simultaneously or quantify the uncertainty of one player's next result. The archive repeats players, teams share matches, rates have different denominators and inputs include discrete and correlated measurements.

### 2. Did knowing the feature help next season?

[Individual and group checks](results/information.csv) use the EBM. Remove one column or one group, fit the model again on each earlier training set, then compare absolute errors on the same later players. Gain = error without the information minus error with the full model. Positive values mean that removing it hurt. In rows beginning with “vs”, gain is that other method’s error minus the full EBM error. Units match the outcome. The heatmap divides the group gain by full EBM MAE before showing it as a percentage.

The [paired differences](results/error_differences.csv) preserve all five outcomes and both sides of each comparison. Each of 10,000 samples draws 157 test players with replacement, keeping every scored season for each ID. The same draws are used across comparisons. The sample averages divide by the number of player-seasons in the draw. The seed is 42. The pointwise bounds are the 2.5th and 97.5th percentiles. This second exercise holds the forecasts fixed. It asks how much the measured difference varies with the mix of test players.

### 3. What if one result stands out just because there are so many?

The [wider ranges](results/broad_ranges.csv) treat the 120 single-variable comparisons and 45 group comparisons as two separate families. In each player draw, subtract the original gain from the resampled gain and divide by the bootstrap standard deviation for that comparison. Record the largest absolute standardized change within each family. Use its 95th percentile as a multiplier on each bootstrap standard deviation, centred at the original gain. This is an exploratory max-deviation check, not an adjustment of the shape plots or method comparisons.

All of the resampling exercises leave dependence from teammates, shared seasons and overlapping training windows unresolved. They describe these historical data. There is no claim of exact coverage, a scouting threshold, a confirmed discovery or a causal effect. The three-player case and the examples in the notebook were chosen after inspecting the archive.

## Sources and further reading

- [InterpretML, *Explainable Boosting Machine*, “How it Works”](https://interpret.ml/docs/ebm.html). Feature-by-feature boosting and bagging motivate the teaching code.
- Haimo Fang, Kevin Tan, Jonathan Pipping-Gamón and Giles Hooker, [*Statistical Inference for Explainable Boosting Machines*](https://arxiv.org/pdf/2601.18857#page=3), AISTATS 2026. The arXiv PDF gives Assumption 2.1 and Algorithm 1 on p. 3, Theorem 4.12 and §5 on p. 7, and a bootstrap comparison under a different simulation design in Table 1 on p. 9. The [proceedings entry](https://proceedings.mlr.press/v300/fang26a.html), pp. 2683–2691, uses Jonathan Pipping.
- Jing Lei, Max G’Sell, Alessandro Rinaldo, Ryan J. Tibshirani and Larry Wasserman, [*Distribution-Free Predictive Inference for Regression*](https://arxiv.org/pdf/1604.04173#page=36), §6.2, arXiv PDF p. 36. Their global leave-one-covariate-out measure motivates the absolute-error comparison. Using groups, rolling seasons and resampled players is an adaptation.
- James G. MacKinnon, Morten Ørregaard Nielsen and Matthew D. Webb, [*Cluster-Robust Inference: A Guide to Empirical Practice*](https://arxiv.org/pdf/2205.03285#page=31), §5.2, arXiv PDF p. 31. It explains drawing entire clusters. The two resampling exercises here apply that idea to player records.
- Bradley Efron and Robert J. Tibshirani, *An Introduction to the Bootstrap*, first edition, 1993, §13.3, pp. 170–174, on percentile intervals.
- [Wharton Moneyball, *Rethinking How We Measure Soccer Performance*](https://knowledge.wharton.upenn.edu/podcast/moneyball/rethinking-how-we-measure-soccer-performance/). Jonathan Pipping discusses chances that never become shots. A similar question here is how to count dangerous passes prevented before a defender even has to intercept one.
