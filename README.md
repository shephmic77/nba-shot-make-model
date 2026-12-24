# NBA Shot Make Probability Model

How likely is an NBA shot to go in, given how and where it was taken and who took it? This project predicts that probability from about 1.09 million real shots across five seasons, then uses the model to find the league's best shot makers.

[Portfolio project card](https://michael-shepherd.vercel.app/?project=shotmake)

**Result:** on the 2025-26 season, which the model never trained on, it reached a **log loss of 0.6337**. That's **8.4% better** than always predicting the league-average make rate.

![Best shot makers of 2025-26](results/charts/top_shot_makers.png)

## Who beat the model

The shot-details model estimates how often a typical shooter would make each shot. Comparing that with what actually happened separates shot making from shot difficulty.

Kevin Durant led 2025-26 with about **266 field-goal points above expectation**. Nikola Jokić was the most efficient of the top group, at about 21 points above expectation per 100 shots. The full list of players with 500+ shots is in [`results/shot_makers_2025_26.csv`](results/shot_makers_2025_26.csv).

## How it was validated

The model trains only on past seasons and predicts a later one, which is how it would be used in practice.

| Season | Role | Trained on |
|---|---|---|
| 2023-24 and 2024-25 | Compare models and choose settings | All earlier seasons |
| 2025-26 | Final test, scored once | All earlier seasons |

Each feature layer below was kept only if it helped on both validation seasons.

| Model | 2023-24 | 2024-25 | 2025-26 test |
|---|---:|---:|---:|
| Constant make rate | 0.6919 | 0.6910 | 0.6915 |
| Logistic regression | 0.6448 | 0.6436 | 0.6442 |
| Gradient boosting: shot details only | 0.6359 | 0.6360 | 0.6367 |
| + game situation | 0.6354 | 0.6355 | 0.6362 |
| + player and defense history | **0.6338** | **0.6332** | **0.6337** |

Lower is better. On the test season, the final model has an AUC of 0.670 and predicted a 47.3% make rate against an actual 47.1%. Resampling whole games gives a 95% interval of 0.0564 to 0.0593 for its improvement over the constant baseline.

## What matters most

![Feature importance](results/charts/feature_importance.png)

Shot type and location do most of the work. Shooter history adds a smaller but clear gain: together, player and defense history and game situation improve log loss by 0.0027 to 0.0035 (95% interval) over shot details alone.

These numbers show what the model relies on. They don't show what causes shots to go in.

## Are the probabilities trustworthy?

![Calibration chart](results/charts/calibration.png)

Mostly yes: shots given a 60% chance go in close to 60% of the time. That matters when the probabilities feed into something like expected points.

## Features

| Group | Features | Why |
|---|---|---|
| Shot details | Distance, court position, angle, corner three, zone, shot type | Describes how hard the shot is |
| Game situation | Period, time left in the period, end-of-period flag, home or away, month | Captures rushed shots and game context |
| Shooter history | Makes above expectation so far, shots taken, three-point rate | Estimates skill separately from shot difficulty |
| Defense history | Opponent's makes allowed above expectation so far | Estimates how good the defense has been |

**Avoiding leakage:** history features use only games played on earlier dates, and `tests/test_features.py` checks this. Test-season predictions can use earlier games from that same season, as a live model could.

## Limitations

- **No defender tracking.** Public shot logs don't include defender distance, which is a major factor in shot difficulty. Some of what looks like shot making may be getting more open looks.
- **Shot type is recorded after the shot.** That's fine for analyzing shots, but a pre-shot model wouldn't know it yet.
- **Expected points exclude free throws.** The leaderboard measures field goals only.
- **One test season.** A single season can't show how stable the results are from year to year.
- **Season-long totals favor volume.** Players who take more shots have more chances to build a large total, so check the per-100-shots column too.

**What I'd try next:** add play-by-play context such as score margin and shot-clock estimates, weight recent games more heavily, and test whether players' shot making carries over from one season to the next.

## Run it

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.download_data      # About 225 MB once extracted
python -m src.train              # About 10 minutes; rewrites results/
python -m unittest discover tests
```

## Project layout

```text
src/download_data.py   Downloads the shot logs
src/features.py        Cleans shots and builds features
src/train.py           Trains, validates, tests, and writes results
tests/                 Checks that features don't leak future games
results/               Metrics, charts, and the shot-maker table
```

## Data

Shot logs for 2021-22 through 2025-26 come from the public [shufinskiy/nba_data](https://github.com/shufinskiy/nba_data) archive, which collects them from NBA.com. The raw data isn't stored in this repo; the download script fetches it. It's used here for non-commercial analysis, and this project isn't affiliated with the NBA or any team.

## AI assistance

I used AI tools, including Claude, as coding and analysis assistants. I reviewed the results and can explain the modeling decisions.

## License

Code is released under the [MIT License](LICENSE). Data from outside sources keeps its original terms.
