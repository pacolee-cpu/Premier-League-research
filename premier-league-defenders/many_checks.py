"""An exploratory multiple-comparisons check for the two LOCO tables.

Use the SAME player draws as season_test.bootstrap. Each draw takes the
largest absolute standardized change across all comparisons in one family.
The resulting range is deliberately wider than a pointwise interval.
"""
import pandas as pd
import numpy as np
from players import OUT, save, FEATURES, GROUPS, TARGETS


def broad_ranges(frame, columns, kind):
    ids = np.sort(frame.id.unique())
    n = len(ids)
    weights = np.random.default_rng(42).multinomial(n, np.ones(n)/n, size=10000)
    summaries, averages = [], []
    for outcome in TARGETS:
        matrix = frame[frame.target==outcome].set_index("id")[columns]
        g = matrix.groupby(level=0)
        tot = g.sum().reindex(ids)
        assert not tot.isna().any().any()
        sample = weights @ tot.values / (weights @ g.size().loc[ids].values)[:,None]
        summaries.append(sample)
        averages.extend(matrix.mean().values)
    sample = np.hstack(summaries)
    center = np.array(averages)
    sd = sample.std(axis=0,ddof=1)
    assert (sd>0).all()
    maximum = np.max(np.abs((sample-center)/sd),axis=1)
    critical = np.quantile(maximum,0.95)
    return pd.DataFrame({
        "target": np.repeat(TARGETS,len(columns)),
        "kind":kind, "name":columns*len(TARGETS),
        "gain":center, "bootstrap_sd":sd, "multiplier":critical,
        "broad_low":center-critical*sd, "broad_high":center+critical*sd
    })


if __name__=="__main__":
    checks = pd.read_csv(OUT/"error_differences.csv")
    result = pd.concat([broad_ranges(checks,FEATURES,"feature"),
                        broad_ranges(checks,list(GROUPS),"group")])
    save(result,"broad_ranges.csv")
    print(result[result.broad_low>0].round(4).to_string(index=False))
