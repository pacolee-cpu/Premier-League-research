"""Rolling season tests, model comparisons and one-at-a-time information checks."""
import numpy as np
import pandas as pd
from players import (FEATURES, GROUPS, TARGETS, YEARS, YCOLS, baselines, cases,
                     make_history, save, split)
from trees import Grid, averaged, bound, ebm, linear


def assess(history, minimum, duels, main):
    data = cases(history,minimum,duels)
    predictions, coverage, details, checks = [],[],[],[]
    for yr in YEARS:
        tr, te = split(data,yr)
        x, y = tr[FEATURES].to_numpy(float), tr[YCOLS].to_numpy(float)
        new = te[FEATURES].to_numpy(float)
        grid = Grid(x,tr.id.values)
        models = baselines(tr,te)
        models["Linear"] = bound(linear(x,y,new))
        for name,fit in [("EBM",ebm),("iEBM-style",averaged)]:
            base, curves = fit(grid,y)
            terms = grid.terms(new,curves)
            models[name] = bound(base+terms.sum(axis=1))
            if main and yr == YEARS[-1]:
                for k,label in enumerate(TARGETS):
                    table = te[["id","player","club","target_year","scored"]].copy()
                    table["model"],table["target"] = name,label
                    table["base"],table["prediction"] = base[k],models[name][:,k]
                    table["observed"] = te[YCOLS[k]]
                    table[FEATURES] = terms[:,:,k]
                    details.append(table)
        cohort = history[history.year == yr-1]
        enough = cohort[cohort.minutes >= minimum]
        ok = enough[(enough.air_n >= duels)&(enough.ground_n >= duels)]
        one_club = ok[ok.team.notna()]
        coverage.append([minimum,duels,yr,len(tr),len(enough),len(ok),len(one_club),
                         len(te),int(te.scored.sum())])
        for k,label in enumerate(TARGETS):
            table = te[["id","player","club","target_year","scored"]].copy()
            table["target"] = label
            table["observed"] = te[YCOLS[k]]
            for name,values in models.items():
                table[name] = values[:,k]
            predictions.append(table)
        if main:
            keep = te.scored.to_numpy()
            truth = te[YCOLS].to_numpy(float)[keep]
            err = np.abs(models["EBM"][keep]-truth)
            gains = {}
            for group,cols in list(GROUPS.items())+[(f,[f]) for f in FEATURES]:
                # Refit, keeping players, folds, grid and the other settings fixed.
                drop = [FEATURES.index(f) for f in cols]
                reduced = ebm(grid,y,omit=drop)
                pred = bound(grid.predict(new[keep],reduced))
                gains[group] = np.abs(pred-truth)-err
            for name,values in models.items():
                if name != "EBM":
                    gains["vs "+name] = np.abs(values[keep]-truth)-err
            for k,target in enumerate(TARGETS):
                d = te.loc[keep,["id","target_year"]].copy()
                d["target"] = target
                for key,v in gains.items():
                    d[key] = v[:,k]
                checks.append(d)
        print("Scored",yr,int(te.scored.sum()),"of",len(te),flush=True)

    all_pred = pd.concat(predictions,ignore_index=True)
    valid = all_pred[all_pred.scored]
    metrics = []
    for yr,subset in list(valid.groupby("target_year"))+[("all",valid)]:
        for target,group in subset.groupby("target"):
            for name in models:
                error = group[name]-group.observed
                metrics.append([minimum,duels,yr,target,name,len(group),
                                group.id.nunique(),error.abs().mean(),np.sqrt((error**2).mean())])
    if main:
        save(all_pred,"predictions.csv")
        save(pd.concat(details),"player_effects.csv")
        diffs = pd.concat(checks,ignore_index=True)
        save(diffs,"error_differences.csv")
        save(bootstrap(diffs),"information.csv")
    return metrics,coverage


def bootstrap(diffs, draws=10_000):
    """Paired player bootstrap on fixed predictions. Repeated seasons stay together."""
    players = np.sort(diffs.id.unique())
    n = len(players)
    rng = np.random.default_rng(42)
    weights = rng.multinomial(n,np.ones(n)/n,size=draws)
    results = []
    for target,frame in diffs.groupby("target"):
        matrix = frame.drop(columns=["target_year","target"])
        grouped = matrix.groupby("id",sort=True)
        assert np.array_equal(grouped.size().index,players)
        totals = grouped.sum()
        samples = (weights@totals.to_numpy())/(weights@grouped.size().to_numpy())[:,None]
        lo,hi = np.quantile(samples,[.025,.975],axis=0)
        yearly = frame.drop(columns=["id","target"]).groupby("target_year").mean()
        for j,name in enumerate(totals):
            kind = "group" if name in GROUPS else "feature" if name in FEATURES else "model"
            results.append([target,kind,name,frame[name].mean(),lo[j],hi[j],
                            int((yearly[name]>0).sum()),*yearly[name].values])
    return pd.DataFrame(results,columns=["target","kind","name","gain","p025","p975",
                    "years_positive"]+[str(s) for s in YEARS])


if __name__=="__main__":
    history = make_history()
    scores, counts = [], []
    for minutes,duels in [(900,20),(1350,30)]:
        metrics,coverage = assess(history, minutes, duels, minutes==900)
        scores.extend(metrics)
        counts.extend(coverage)
    save(pd.DataFrame(scores,columns=["min_minutes","min_duels","year","target","model",
                                      "rows","players","mae","rmse"]),"scores.csv")
    save(pd.DataFrame(counts,columns=["min_minutes","min_duels","target_year","train",
                    "minutes_ok","duels_ok","single_club","predicted","scored"]),"coverage.csv")
