"""Comparing two policies: exact tests, power, peeking and a betting test (chapter 3).

n10 = pairs in which only A failed, n01 = pairs in which only B failed.
crash_grid / pair_table : failure rates of cart policies by quadrature, no simulation noise
sign_p, fisher_p        : exact two-sided p-values for paired and for separate trials
bet_log_wealth          : log wealth of the uniform mixture of bets on discordant pairs
day_log_wealth          : the same bet placed once a day on the daily score, any number in [-1, 1]
"""
import numpy as np
from scipy import special, stats
from . import cart


def crash_grid(w, n_mu=161, n_v=96, n_e=48, sd=cart.MU_SD, centre=cart.MU_NOM):
    """Crash probability given friction and start speed, averaged over the sensor error: (n_mu, n_v)."""
    a, b = (cart.MU_LO - centre) / sd, (cart.MU_HI - centre) / sd
    mu = stats.truncnorm.ppf((np.arange(n_mu) + .5) / n_mu, a, b, centre, sd)
    v = cart.V_LO + (np.arange(n_v) + .5) / n_v * (cart.V_HI - cart.V_LO)
    e = stats.norm.ppf((np.arange(n_e) + .5) / n_e) * cart.EPS_SD
    return (cart.final_distance(w, mu[:, None, None], v[None, :, None], e) < 0).mean(-1)


def pair_table(wa, wb, **kw):
    """Joint outcome of A and B sharing the day and the start speed, each with its own sensor error."""
    A, B = crash_grid(wa, **kw), crash_grid(wb, **kw)
    pa, pb, both = A.mean(), B.mean(), (A * B).mean()
    day = (A.mean(1) * B.mean(1)).mean()
    s = np.sqrt(pa * (1 - pa) * pb * (1 - pb))
    return dict(pa=pa, pb=pb, both=both, p10=pa - both, p01=pb - both,
                corr_day=(day - pa * pb) / s, corr_pair=(both - pa * pb) / s)


def tabulated(f):
    """Counts are small whole numbers, so large arrays are looked up instead of recomputed."""
    def g(n10, n01):
        a, b = np.asarray(n10), np.asarray(n01)
        top = max(a.max(initial=0), b.max(initial=0)) + 1
        if a.size <= 4 * top**2 or a.shape != b.shape: return f(a, b)
        i = np.arange(top)
        return f(*np.broadcast_arrays(i[:, None], i))[a, b]
    g.__doc__ = f.__doc__
    return g


@tabulated
def sign_p(n10, n01):
    """Two-sided exact p-value: are the discordant pairs a fair coin?"""
    a, b = np.asarray(n10), np.asarray(n01)
    n, k = a + b, np.minimum(a, b)
    return np.where(n == 0, 1.0, np.minimum(1.0, 2 * stats.binom.cdf(k, np.maximum(n, 1), .5)))


def fisher_p(n, kmax):
    """Two-sided Fisher p-values for every pair of counts 0..kmax, n separate trials per policy."""
    P = np.ones((kmax + 1, kmax + 1))
    f = special.gammaln(np.arange(2 * n + 1) + 1.0)
    one = f[n] - f[:n + 1] - f[n::-1]                             # log binomial coefficients C(n, k)
    for K in range(1, 2 * kmax + 1):
        a = np.arange(max(0, K - n), min(n, K) + 1)
        pm = np.exp(one[a] + one[K - a] - (f[2 * n] - f[K] - f[2 * n - K]))
        order = np.argsort(pm); cum = np.cumsum(pm[order])
        p = cum[np.searchsorted(pm[order], pm * (1 + 1e-9), side="right") - 1]
        ok = (a <= kmax) & (K - a <= kmax)
        P[a[ok], K - a[ok]] = np.minimum(1, p[ok])
    return P


def sign_power(n, p10, p01, alpha=.05):
    """(chance of finding A better, chance of finding B better) with n independent pairs."""
    q = p10 + p01
    j = np.arange(n + 1); pj = stats.binom.pmf(j, n, q)
    crit = stats.binom.ppf(alpha / 2, j, .5)                      # largest k with cdf <= alpha/2
    crit = np.where(stats.binom.cdf(crit, j, .5) > alpha / 2, crit - 1, crit)
    return tuple(min(1.0, float((pj * stats.binom.cdf(crit, j, x / q)).sum())) for x in (p10, p01))


def fisher_power(n, pa, pb, alpha=.05):
    kmax = int(min(n, stats.binom.ppf(1 - 1e-7, n, max(pa, pb)) + 1))
    P, k = fisher_p(n, kmax), np.arange(kmax + 1)
    w = np.outer(stats.binom.pmf(k, n, pa), stats.binom.pmf(k, n, pb)) * (P <= alpha)
    return min(1.0, float(np.triu(w, 1).sum())), min(1.0, float(np.tril(w, -1).sum()))


def z_power(n, pa, pb):
    """Chance of any verdict from the pooled two-proportion z test at 5%, n separate trials per policy."""
    k = np.arange(n + 1); a, b = np.meshgrid(k, k, indexing="ij"); s = (a + b) / (2 * n)
    hit = np.abs(a - b) / n > stats.norm.ppf(.975) * np.sqrt(2 * s * (1 - s) / n)
    return float((np.outer(stats.binom.pmf(k, n, pa), stats.binom.pmf(k, n, pb)) * hit).sum())


@tabulated
def bet_log_wealth(n10, n01):
    a, b = np.asarray(n10, float), np.asarray(n01, float)
    return (a + b) * np.log(2) + special.gammaln(a + 1) + special.gammaln(b + 1) - special.gammaln(a + b + 2)


def day_log_wealth(z, n_bets=40):
    """z: (..., D) daily scores in [-1, 1], positive when A did better. Log wealth after each day."""
    lam = (np.arange(n_bets) + .5) / n_bets * 2 - 1
    logs = np.cumsum(np.log1p(np.asarray(z, float)[..., None] * lam), axis=-2)
    return special.logsumexp(logs, axis=-1) - np.log(n_bets)


def ever_reject(reject, theta, jmax):
    """Exact chance that a rule reject(n10, n01), checked after every discordant pair, has fired by pair j.

    theta = chance that a discordant pair is one where only B failed. Returns (for A, for B), each (jmax+1,).
    """
    alive, forA, forB = np.zeros(jmax + 2), np.zeros(jmax + 1), np.zeros(jmax + 1)
    alive[0] = 1.0                                                # indexed by n01
    for j in range(1, jmax + 1):
        new = alive * (1 - theta); new[1:] += alive[:-1] * theta
        b = np.arange(jmax + 2); hit = (b <= j) & reject(np.maximum(j - b, 0), b)
        forA[j] = forA[j - 1] + new[hit & (b > j - b)].sum()
        forB[j] = forB[j - 1] + new[hit & (b < j - b)].sum()
        alive = np.where(hit, 0, new)
    return forA, forB


def over_pairs(by_discordant, n, q):
    """Turn 'by discordant pair j' into 'by pair n', when a pair is discordant with chance q."""
    j = np.arange(len(by_discordant))
    return np.array([(stats.binom.pmf(j, k, q) * by_discordant).sum() for k in np.atleast_1d(n)])
