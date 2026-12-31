"""Make a season-end scouting sheet. The next year's results stay separate."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
YEARS = list(range(2021, 2026))  # starting years of the five forecast seasons
TARGETS = ["air", "ground", "interceptions", "tackles", "clearances"]
NAMES = ["Aerial duels won", "Ground duels won", "Interceptions",
         "Tackles won", "Clearances"]
GROUPS = {
    "Size": ["height", "weight"],
    "Age and experience": ["age", "seasons", "past_minutes"],
    "Playing time": ["minutes", "starts"],
    "Context": ["possession", "passes90", "year"],
    "Aerial duels": ["air_rate", "air_hist", "air90", "past_air_n"],
    "Ground duels": ["ground_rate", "ground_hist", "ground90", "past_ground_n"],
    "Interceptions": ["interceptions_rate", "interceptions_hist"],
    "Tackles": ["tackles_rate", "tackles_hist"],
    "Clearances": ["clearances_rate", "clearances_hist"]
}
FEATURES = [f for group in GROUPS.values() for f in group]
LABELS = ["Height (cm)", "Weight (kg)", "Age on Aug 1", "Seasons played",
          "Total minutes", "Minutes this season", "Starts this season",
          "Team possession (%)", "Passes / 90", "Season start year",
          "Air won (%)", "Air won, history (%)", "Air duels / 90", "Total air duels",
          "Ground won (%)", "Ground won, history (%)", "Ground duels / 90", "Total ground duels",
          "Interceptions / 90", "Interceptions, history / 90",
          "Tackles won / 90", "Tackles won, history / 90",
          "Clearances / 90", "Clearances, history / 90"]
assert len(FEATURES)==len(LABELS)==24
YCOLS = ["next_"+f for f in TARGETS]


def make_history():
    d = pd.read_csv(ROOT / "data" / "defenders.csv")
    teams = pd.read_csv(ROOT / "data" / "teams.csv")
    assert not d.duplicated(["id","year"]).any()
    d = d[d.minutes > 0].sort_values(["id","year"]).copy()
    d = d.merge(teams[["year","team","possession"]], how="left",
                on=["year","team"], validate="many_to_one")
    assert (d.possession.isna() == d.team.isna()).all()
    # The provider leaves many zero counts blank, especially for substitutes.
    counts = ["air_n","air_w","ground_n","ground_w","interceptions",
              "tackles","clearances","starts","passes"]
    d[counts] = d[counts].fillna(0)
    by_player = d.groupby("id")
    d["seasons"] = by_player.cumcount() + 1
    d["past_minutes"] = by_player.minutes.cumsum()
    d["passes90"] = 90*d.passes/d.minutes
    for kind in ["air","ground"]:
        n, w = kind+"_n", kind+"_w"
        assert (d[w] <= d[n]).all()
        d["past_"+n] = by_player[n].cumsum()
        d[kind+"_rate"] = 100*d[w] / d[n].replace(0,np.nan)
        d[kind+"_hist"] = 100*by_player[w].cumsum() / d["past_"+n].replace(0,np.nan)
        d[kind+"90"] = 90*d[n]/d.minutes
    for action in TARGETS[2:]:
        d[action+"_rate"] = 90*d[action]/d.minutes
        d[action+"_hist"] = 90*by_player[action].cumsum()/d.past_minutes
    return d


def cases(history, min_minutes=900, min_duels=20):
    # Apply playing-time rules before joining labels. A transfer can still be
    # scored next year even if its team context is ambiguous.
    d = history
    regular = d[(d.minutes >= min_minutes) & (d.air_n >= min_duels)
                & (d.ground_n >= min_duels)].copy()
    available = regular.dropna(subset=FEATURES).copy()
    available["target_year"] = available.year + 1
    available = available[available.target_year <= 2025]
    labels = regular[["id","year"]+[f+"_rate" for f in TARGETS]].copy()
    labels.columns = ["id","target_year"] + YCOLS
    paired = available.merge(labels, how="left", on=["id","target_year"], validate="one_to_one")
    paired["scored"] = paired[YCOLS].notna().all(axis=1)
    return paired.sort_values(["target_year","id"]).reset_index(drop=True)


def split(data, season):
    train = data[data.scored & (data.target_year < season)].copy()
    test = data[data.target_year == season].copy()
    assert train.target_year.max() < season and (test.year == season-1).all()
    return train, test


def baselines(train, test):
    last = test[[f+"_rate" for f in TARGETS]].to_numpy(float)
    history = test[[f+"_hist" for f in TARGETS]].to_numpy(float)
    # Add 50 average duels for percentages or ten average games for rates.
    reference = train[YCOLS].mean().to_numpy()
    exposure = test[["past_air_n","past_ground_n"]+["past_minutes"]*3].to_numpy(float)
    weight = np.array([50,50,900,900,900])
    blend = (exposure*history + weight*reference)/(exposure+weight)
    return {"Last season": last, "All seasons": history, "Blend": blend}


def save(table, name):
    OUT.mkdir(exist_ok=True)
    table.to_csv(OUT / name, index=False, float_format="%.9g")


if __name__ == "__main__":
    h = make_history()
    rows = cases(h)
    print(rows.groupby("target_year").scored.agg(["size","sum"]))
    print(len(rows[(rows.target_year<2025)&rows.scored]),"final training rows")
