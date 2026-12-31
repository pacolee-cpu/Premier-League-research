"""Refit both teaching models on whole-player bootstrap samples.

Default: 1,000 draws with seed 2601. Smaller numbers are for checking code.
The reported envelopes are stability checks, not simultaneous confidence bands.
"""
from concurrent.futures import ProcessPoolExecutor
from argparse import ArgumentParser
import os
import numpy as np
import pandas as pd
from players import make_history, cases, split, save, FEATURES, TARGETS, YCOLS
from trees import Grid, ebm, averaged

MODELS = ("EBM","iEBM-style")
STATE = None


def training_data():
    train,_ = split(cases(make_history()),2025)
    return Grid(train[FEATURES].to_numpy(float),train.id.values),train[YCOLS].to_numpy(float)


def one_refit(seed):
    global STATE
    if STATE is None:
        STATE = training_data()
    grid, y = STATE
    n = grid.nplayers
    tickets = np.random.default_rng(seed).integers(n, size=n)
    weights = np.bincount(tickets,minlength=n)[grid.index]
    # Integer weights are the number of copies of this player's complete record.
    return np.stack([fit(grid,y,weights)[1] for fit in (ebm,averaged)])


def collect(draws, jobs):
    seeds = np.random.SeedSequence(2601).spawn(draws)
    if jobs == 1:
        return np.stack([one_refit(s) for s in seeds])
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        return np.stack(list(pool.map(one_refit,seeds,chunksize=4)))


def main(draws, jobs):
    grid, y = training_data()
    print(f"Refitting {draws} times over {grid.nplayers} players and {len(y)} seasons",flush=True)
    fits = [model(grid,y) for model in (ebm,averaged)]
    samples = collect(draws,jobs)
    assert np.isfinite(samples).all()
    low,high = np.quantile(samples,[.025,.975],axis=0)
    output = []
    contrasts = []
    # Use observed values on either side of a cut, so the bins can be read
    # directly from the table. The central line uses the original training fit.
    for a,model in enumerate(MODELS):
        base, curves = fits[a]
        for j,feature in enumerate(FEATURES):
            vals = grid.x[:,j]
            edges = grid.edges[j]
            boundaries = np.r_[vals.min(),edges,vals.max()]
            points = np.quantile(vals,[.25,.75],method="nearest")
            i1,i2 = np.searchsorted(edges,points,side="right")
            counts = np.bincount(grid.codes[:,j],minlength=len(edges)+1)
            assert counts.sum()==len(y)
            for k,target in enumerate(TARGETS):
                diff = samples[:,a,j,i2,k] - samples[:,a,j,i1,k]
                lo,hi = np.quantile(diff,[.025,.975])
                contrasts.append([model,target,feature,*points,
                                  curves[j,i2,k]-curves[j,i1,k],lo,hi])
                for i,count in enumerate(counts):
                    output.append([model,target,feature,i,boundaries[i],boundaries[i+1],
                                   count,base[k],curves[j,i,k],low[a,j,i,k],high[a,j,i,k],draws])
    save(pd.DataFrame(output,columns=["model","target","feature","bin","left","right",
            "rows","base","effect","p025","p975","draws"]),"shapes.csv")
    save(pd.DataFrame(contrasts,columns=["model","target","feature","x25","x75",
            "effect75_minus_25","p025","p975"]),"contrasts.csv")
    print("Shape tables saved.",flush=True)


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("--draws",type=int,default=1000)
    p.add_argument("--jobs",type=int,default=min(4,os.cpu_count() or 1))
    args = p.parse_args()
    main(args.draws,args.jobs)
