"""Finite-pool Bayesian preference search with a logistic Laplace approximation."""
import numpy as np
from scipy.special import expit, ndtr
from scipy.spatial.distance import cdist

def weighted(history):
    for a,b,v in history:
        for _ in range(4 if v.startswith('love_') else 1):
            yield a,b,v.removeprefix('love_')

def rank(features, history, rng, preference=None, *, trait_scores=None, champion=None, forecasts=None, excluded=()):
    x = np.asarray(features, float)
    n = len(x)
    seen, wins, rejected, rows, targets = set(), set(), set(), [], []
    for a,b,v in weighted(history):
        seen.update((a,b))
        if v == 'neither':
            rejected.update((a,b))
            continue
        row = np.zeros(n)
        row[a], row[b] = 1,-1
        rows.append(row)
        targets.append({'left':1,'right':0,'tie':.5}[v])
        if v != 'tie':
            wins.add(a if v=='left' else b)
    # GP prior over portraits. Diagonal captures individual differences.
    K = np.exp(-cdist(x,x,'sqeuclidean')/1.2) + .25*np.eye(n)
    mean, cov = np.zeros(n), K
    if rows:
        D = np.array(rows)
        KD = K @ D.T
        for _ in range(8):
            f = D @ mean
            p = expit(f)
            w = np.maximum(p*(1-p),1e-6)
            A = D@KD + np.diag(1/w)
            mean = KD @ np.linalg.solve(A, f+(targets-p)/w)
        cov = K - KD @ np.linalg.solve(A,KD.T)
    if preference is not None:
        mean += x @ np.asarray(preference)
    if trait_scores is not None:
        mean += np.asarray(trait_scores)
    if forecasts is not None:
        forecasts.extend(mean.tolist())
    best = sorted(wins-rejected,key=lambda i:-mean[i])
    free = sorted(set(range(n))-seen-set(excluded))
    if champion is not None:
        # A previous favourite also remains unavailable after being dethroned.
        free = [i for i in free if i not in (0,champion)]
        def improvement(i):
            gap = mean[i]-mean[champion]
            sd = np.sqrt(max(1e-10,cov[i,i]+cov[champion,champion]-2*cov[i,champion]))
            z = gap/sd
            return gap*ndtr(z) + sd*np.exp(-.5*z*z)/np.sqrt(2*np.pi)
        pair = [champion,max(free,key=improvement)] if free else []
        return pair, [champion]+[i for i in best if i!=champion]
    if len(free)<2:
        return [], best
    if len(history)<5 and preference is None:
        # Maximin coverage across the opening rounds
        def far(ids):
            return max(free,key=lambda i:min(1-K[i,j] for j in ids))
        a = far(seen) if seen else int(rng.choice(free))
        b = far(seen|{a})
    else:
        a = max(free,key=lambda i:mean[i])
        b = max((i for i in free if i!=a),key=lambda i:
                mean[i]+1.4*np.sqrt(max(0,cov[i,i]+cov[a,a]-2*cov[i,a])))
    return ([a,b] if rng.random()<.5 else [b,a]), best
