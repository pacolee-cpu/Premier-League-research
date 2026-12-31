"""Check input dates, scoring, ablation arithmetic and every term in the charts."""
import json
import numpy as np
import pandas as pd
from players import *

def check():
    labels = json.loads((ROOT/'data'/'labels.json').read_text())
    assert labels["features"]==FEATURES and labels["labels"]==LABELS
    assert labels["groups"]==list(GROUPS) and labels["names"]==NAMES
    history = make_history()
    rows = cases(history)
    assert len(history)==1939 and len(rows)==1153
    tr,last = split(rows,2025)
    assert (len(tr),tr.id.nunique())==(659,246)
    predictions = pd.read_csv(OUT/"predictions.csv")
    good = predictions[predictions.scored]
    assert len(predictions)==574*5 and len(good)==352*5 and good.id.nunique()==157
    assert not predictions.duplicated(["id","target_year","target"]).any()
    assert set(YCOLS).isdisjoint(FEATURES)
    for yr in YEARS:
        _, test = split(rows,yr)
        assert test.scored.sum()==[70,74,69,68,71][yr-2021]
        # Deleting every future season must preserve the available set and inputs.
        short = cases(history[history.year<yr])
        short = short[short.target_year==yr]
        assert np.allclose(short[["id"]+FEATURES],test[["id"]+FEATURES])
        actual = history[history.year==yr].set_index("id")
        for target in TARGETS:
            part = good[(good.target==target)&(good.target_year==yr)]
            assert np.allclose(part.observed,actual.loc[part.id,target+"_rate"])
    scores = pd.read_csv(OUT/"scores.csv")
    for row in scores[scores.min_minutes==900].itertuples():
        a=good[good.target==row.target]
        if row.year!="all":
            a=a[a.target_year==int(row.year)]
        err=a[row.model]-a.observed
        assert len(a)==row.rows and abs(err.abs().mean()-row.mae)<1e-6
        assert abs(np.sqrt((err**2).mean())-row.rmse)<1e-6
    shape = pd.read_csv(OUT/"shapes.csv")
    actual = pd.read_csv(OUT/"player_effects.csv")
    contrasts = pd.read_csv(OUT/"contrasts.csv")
    assert shape.draws.eq(1000).all() and len(contrasts)==240
    assert (shape.rows>0).all() and (shape.p975>=shape.p025).all()
    assert len(actual)==2*5*109
    assert np.allclose(actual.base+actual[FEATURES].sum(axis=1),actual.prediction,atol=1e-6)
    test_x = last.set_index("id")
    count=0
    for (model,target,feature),s in shape.groupby(["model","target","feature"]):
        c = actual[(actual.target==target)&(actual.model==model)]
        cuts=s.left.to_numpy()[1:]
        bins = np.searchsorted(cuts,test_x.loc[c.id,feature],side="right")
        assert np.allclose(s.effect.to_numpy()[bins],c[feature],atol=1e-6)
        assert np.allclose(s.base.iloc[0],c.base)
        assert s.rows.sum()==len(tr) and abs(np.average(s.effect,weights=s.rows))<1e-7
        assert np.array_equal(np.bincount(np.searchsorted(cuts,tr[feature],side="right")),s.rows)
        count+=1
    assert count==240
    for (model,target),c in actual.groupby(["model","target"]):
        target_rows = predictions.query('target_year==2025 and target==@target').set_index("id")
        assert np.allclose(c.prediction,target_rows.loc[c.id,model])
    info = pd.read_csv(OUT/"information.csv")
    broad = pd.read_csv(OUT/"broad_ranges.csv")
    diffs = pd.read_csv(OUT/"error_differences.csv")
    assert len(info)==190 and len(broad)==165
    for r in info.itertuples():
        assert abs(diffs[diffs.target==r.target][r.name].mean()-r.gain)<1e-6
        if r.kind=='model':
            a=good[good.target==r.target]
            diff = (a[r.name[3:]]-a.observed).abs()-(a.EBM-a.observed).abs()
            assert abs(diff.mean()-r.gain)<1.e-6
    print("Verified scores, timing, 240 curves and 26,160 player-specific terms.")

if __name__=="__main__":
    check()
