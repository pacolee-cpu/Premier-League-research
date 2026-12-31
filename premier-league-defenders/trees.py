"""Two small teaching implementations. Each output gets its own additive fit.
Arrays carry the five outcomes together only to save time.
"""
import numpy as np

BINS = 16
CYCLES = 55
STEP = 0.04
BAGS = 4
AVERAGES = 240

class Grid:
    """Training-only cuts. Keep the cut grid and player folds fixed in refits."""
    def __init__(self, x, ids):
        self.x = x
        self.edges = []
        for col in x.T:
            values = np.unique(col)
            mids = values[:-1] + np.diff(values)/2
            if len(values) > BINS:
                q = np.quantile(col, np.arange(1,BINS)/BINS)
                mids = np.unique(mids[np.minimum(np.searchsorted(mids, q),len(mids)-1)])
            self.edges.append(mids)
        self.codes = self.encode(x)
        players, self.index = np.unique(ids, return_inverse=True)
        self.nplayers = len(players)
        order = np.random.default_rng(17).permutation(self.nplayers) % BAGS
        self.fold = order[self.index]

    def encode(self, x):
        return np.array([np.searchsorted(e, c, side="right")
                         for e,c in zip(self.edges,x.T)]).T.copy()

    def center(self, intercept, curves):
        # Compare every refit at the same reference distribution.
        effects = self.terms(self.x,curves)
        means = effects.mean(axis=0)
        return intercept+means.sum(axis=0), curves-means[:,None,:]

    def terms(self, x, curves):
        return curves[np.arange(len(self.edges)),self.encode(x)]

    def predict(self, x, fit):
        base, curves = fit
        return base+self.terms(x,curves).sum(axis=1)


def ebm(grid, y, weights=None, omit=()):
    """Cycle over features. Fit one small residual correction per turn.

    Four fits leave out a different quarter of the training players each time.
    Identical player folds and ordering are used in all drop-column fits.
    """
    n, p = grid.x.shape
    m = y.shape[1]
    if weights is None:
        weights = np.ones(n)
    curves = np.zeros((p,BINS,m))
    base = np.zeros(m)
    # Five separate histograms, one for each target.
    bins = np.arange(BINS)[:,None]
    outputs = np.arange(m)
    for held_out in range(BAGS):
        w = weights * (grid.fold != held_out)
        mean = np.average(y,weights=w,axis=0)
        base += mean/BAGS
        residual = (y-mean)*w[:,None]
        info = []
        for j,col in enumerate(grid.codes.T):
            if j in omit:
                continue
            left = np.bincount(col,weights=w,minlength=BINS).cumsum()[:-1]
            right = w.sum()-left
            cuts = np.flatnonzero((left >= 15) & (right >= 15))
            if not len(cuts):
                continue
            scale = (1/left[cuts]+1/right[cuts])[:,None]
            key = (col[:,None]*m+outputs).ravel()
            info.append((j,col,cuts,key,left,right,scale))
        for _ in range(CYCLES):
            for j,col,cuts,key,left,right,scale in info:
                # Within a bag the weighted residual sums to zero.
                hist = np.bincount(key,weights=residual.ravel(),minlength=BINS*m)
                sums = hist.reshape(BINS,m).cumsum(axis=0)[cuts]
                best = (sums*sums*scale).argmax(axis=0)
                split = cuts[best]
                total = sums[best,outputs]
                change = STEP*np.where(bins<=split, total/left[split], -total/right[split])
                curves[j] += change/BAGS
                residual -= change[col]*w[:,None]
    return grid.center(base,curves)


def averaged(grid, y, weights=None):
    """iEBM-style comparison, with a fixed intercept and random 1-D partitions.

    All trees in a round use one frozen residual. This is a prediction exercise.
    It does not implement the paper's standard errors.
    """
    n,p = grid.x.shape
    m = y.shape[1]
    if weights is None:
        weights = np.ones(n)
    rng = np.random.default_rng(19)
    base = np.average(y, weights=weights, axis=0)
    f = np.zeros((p,BINS,m))
    # Histograms per feature summarize the subsample at each round.
    feat = np.arange(p)[:,None]
    codes = grid.codes.T
    # The response scales differ. Center and clip separately for each outcome.
    bound = np.array([100.,100.,20.,20.,40.])
    for b in range(1,AVERAGES+1):
        residual = y-base-f[feat,codes].sum(axis=0)
        # A random partition merges adjacent bins into at most six leaves.
        cuts = np.argsort(rng.random((p,BINS-1)),axis=1)[:,:5]
        marks = np.zeros((p,BINS),int)
        marks[feat,cuts+1] = 1
        leaf = marks.cumsum(axis=1)+6*feat
        key = leaf[feat,codes].ravel()
        subsample = (rng.random((p,n))<.75)*weights
        count = np.bincount(key,weights=subsample.ravel(),minlength=p*6)
        totals = np.stack([np.bincount(key,weights=(subsample*r).ravel(),minlength=p*6)
                           for r in residual.T],axis=1)
        tree = (totals/np.maximum(1,count)[:,None])[leaf]
        center = np.average(tree[feat,codes],axis=1,weights=weights)
        change = np.clip(tree-center[:,None,:],-bound,bound)
        f += (change-f)/b
    return grid.center(base,2*f)


def linear(x, y, test):
    center = x.mean(axis=0)
    coef = np.linalg.lstsq(x-center, y-y.mean(axis=0),rcond=None)[0]
    return y.mean(axis=0)+(test-center)@coef


def bound(values):
    return np.clip(values,0,[100.,100.,np.inf,np.inf,np.inf])
