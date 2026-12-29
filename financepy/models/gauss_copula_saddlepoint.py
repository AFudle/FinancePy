"""One-factor Gaussian saddlepoint approximation for equal-notional CDS pools.

The public function returns one minus expected tranche loss per unit width.
Use as a Python-level model in CDSTranche.value_bc. Requires NumPy, SciPy and Numba.
"""

from functools import lru_cache
from math import erfc, exp, log, log1p, pi, sqrt

import numpy as np
from numba import njit
from scipy.special import ndtri, roots_hermitenorm

try:
    from ..utils.error import FinError
except ImportError:
    FinError = ValueError


########################################################################################


@lru_cache(maxsize=16)
def _normal_rule(num_points):
    nodes, weights = roots_hermitenorm(num_points)
    weights = weights / sqrt(2.0 * pi)
    # Tranche loss is in [0, 1], so dropping these moves the price below 1e-16.
    keep = weights > 1.0e-18
    return nodes[keep], weights[keep]


########################################################################################


# The numpy error model drops the zero-division check, which blocks vectorisation.
@njit(cache=True, error_model="numpy", fastmath={"reassoc", "contract"})
def _moments(s, p, losses, ends):
    """First three derivatives of the conditional cumulant function.

    Credits are sorted by loss, and ends holds the end of each run of equal
    losses. One exponential per run leaves an inner loop that vectorises.
    """

    first = 0.0
    second = 0.0
    third = 0.0
    start = 0

    for end in ends:
        loss = losses[start]
        up = exp(0.5 * s * loss)  # Half on each side so neither can overflow
        down = 1.0 / up
        total1 = 0.0
        total2 = 0.0
        total3 = 0.0
        for prob in p[start:end]:  # A slice, not p[i], so that it vectorises
            a = prob * up
            b = (1.0 - prob) * down
            inverse = 1.0 / (a + b)
            tilted = a * inverse
            total1 += tilted
            spread = tilted * (b * inverse)
            total2 += spread
            total3 += spread * (1.0 - 2.0 * tilted)
        first += loss * total1
        second += loss * loss * total2
        third += loss * loss * loss * total3
        start = end

    return first, second, third


########################################################################################


@njit(cache=True)
def _saddle(k, p, losses, ends, mean, maximum, start):
    """Safeguarded Newton iteration on the log-odds of the tilted mean.

    log(K'/(maximum - K')) is exactly linear in s for a homogeneous pool and
    close to linear otherwise, so few steps are needed. The start is any known
    (s, K', K''), either (0, mean, variance) or the solution at another strike.
    Returns s and K'' at the saddlepoint.
    """

    s, first, second = start
    if k == first:
        return s, second

    limit = 1400.0 / losses[-1]
    lower = 0.0 if k > mean else -limit
    upper = limit if k > mean else 0.0
    target = log(k / (maximum - k))
    gap = np.inf

    for _ in range(100):
        candidate = 0.5 * (lower + upper)
        previous = gap
        gap = np.inf
        if second > 0.0 and 0.0 < first < maximum:
            slope = second * maximum / (first * (maximum - first))
            gap = target - log(first / (maximum - first))
            newton = s + gap / slope
            if abs(gap) > 0.5 * abs(previous):
                gap = np.inf  # Slow progress, so bisect once and then resume
            elif lower < newton < upper:
                candidate = newton

        if abs(candidate - s) <= 4.0e-16 * abs(s):
            return s, second
        s = candidate

        first, second, third = _moments(s, p, losses, ends)
        error = first - k
        if (
            abs(error) <= 1.0e-6 * abs(k - mean)
            and abs(third * error) < 1.0e-6 * second**2
        ):
            # A closing step with the third derivative leaves an error near 1e-12.
            change = -error / second
            return s + change, second + third * change
        if abs(error) <= 5.0e-15 * k:
            return s, second
        if error > 0.0:
            upper = s
        else:
            lower = s

    raise ValueError("Saddlepoint iteration did not converge")


########################################################################################


@njit(cache=True, fastmath={"reassoc", "contract"})
def _product(p, tilt):
    """Product of 1 - p + p*tilt."""

    product = 1.0
    for prob in p:
        product *= (1.0 - prob) + prob * tilt
    return product


@njit(cache=True, fastmath={"reassoc", "contract"})
def _product_complement(p, tilt):
    """Product of p + (1 - p)*tilt."""

    product = 1.0
    for prob in p:
        product *= prob + (1.0 - prob) * tilt
    return product


@njit(cache=True)
def _rate(s, k, p, losses, ends, maximum):
    """Legendre transform s*k - K(s), taking logarithms of products of credits."""

    # Tilt towards the likelier end so that each factor lies in (0, 1].
    rate = s * k if s < 0.0 else -s * (maximum - k)
    start = 0
    running = 1.0

    for end in ends:
        tilt = exp(-abs(s) * losses[start])
        while start < end:
            stop = min(start + 32, end)
            block = p[start:stop]
            if s < 0.0:
                product = _product(block, tilt)
            else:
                product = _product_complement(block, tilt)

            if product > 1.0e-150:
                running *= product
                if running < 1.0e-150:
                    rate -= log(running)
                    running = 1.0
            else:  # Take logs one at a time if the product could underflow
                for prob in block:
                    if s >= 0.0:
                        prob = 1.0 - prob
                    factor = 1.0 - prob + prob * tilt
                    if factor == 0.0:
                        return np.inf
                    rate -= log(factor)
            start = stop

    return rate - log(running)


########################################################################################


@njit(cache=True)
def _call(k, p, losses, ends, step, mean, variance, start):
    """Approximate E[(L-k)+] for independent Bernoulli losses.

    Also returns (s, K', K'') to start the solution at the next strike.

    Use the normal change of variable in the inversion integral. Subtract
    its double pole analytically and evaluate the smooth remainder at the
    saddle. For equally spaced losses use the discrete double pole.
    """

    maximum = float(losses.sum())

    if k <= 0.0:
        return mean - k, start
    if k >= maximum:
        return 0.0, start

    # The first and last payoff segments can be evaluated exactly.
    smallest = losses[0]
    if k <= smallest:
        return mean - k * (1.0 - np.prod(1.0 - p)), start
    if maximum - k <= smallest:
        return (maximum - k) * np.prod(p), start

    intrinsic = max(mean - k, 0.0)
    if variance == 0.0:
        return intrinsic, start

    delta = k - mean
    sigma = sqrt(variance)
    s, curvature = _saddle(k, p, losses, ends, mean, maximum, start)
    start = (s, k, curvature)

    if abs(s) * max(sigma, losses[-1]) < 0.002:
        # Expansion at the mean avoids subtracting two divergent terms.
        variance_weights = p * (1.0 - p) * losses**2
        skew = variance_weights @ (losses * (1 - 2*p)) / sigma**3
        kurt = variance_weights @ (losses**2 * (1 - 6*p*(1-p))) / variance**2
        correction = (skew**2 - kurt) / 24.0 - step**2 / (12.0 * variance)
        scale = sigma * (1.0 + correction + skew * delta / (6.0*sigma))
        w = abs(delta) / sigma
    else:
        if abs(s) * sigma > 0.1:
            rate = _rate(s, k, p, losses, ends, maximum)
        else:
            # Near the mean the terms cancel, so sum the stable Bernoulli
            # divergences. Reverse the tilt for positive x to avoid
            # exponentiating a large positive number.
            rate = 0.0
            for i in range(len(p)):
                x = s * losses[i]
                prob = p[i]
                if x > 0.0:
                    x = -x
                    prob = 1.0 - prob

                if abs(x) < 0.001:
                    v = prob * (1.0 - prob)
                    rate += v*x*x*(0.5 + (1.0-2.0*prob)*x/3.0
                                   + (1.0-6.0*v)*x*x/8.0)
                else:
                    a = prob * exp(x)
                    b = 1.0 - prob
                    if s > 0.0:
                        b = p[i]
                    log_value = np.log(a + b)
                    if prob < 0.5:
                        log_value = log1p(prob * np.expm1(x))
                    rate += x * a / (a + b) - log_value

        if rate > 700.0:
            return intrinsic, start
        if rate <= 0.0 or curvature <= 0.0:
            raise FinError("Degenerate saddlepoint curvature or rate")

        w = sqrt(2.0 * rate)
        pole = 1.0 / (s*s)
        if step > 0.0:
            z = abs(s) * step
            pole = step**2 * exp(-z) / np.expm1(-z)**2

        scale = abs(delta) / w * (1.0 - 1.0 / w**2) + pole / sqrt(curvature)

    time_value = exp(-0.5*w*w) * scale / sqrt(2*pi) - abs(delta)*0.5*erfc(w/sqrt(2.0))
    upper = mean * (1.0 - k / maximum)
    return min(upper, intrinsic + max(0.0, time_value)), start


########################################################################################


@njit(cache=True)
def _excess(k, p, losses, ends, step, mean, variance, start):
    # Between adjacent attainable losses the call payoff is linear in strike.
    if step == 0.0 or k <= 0.0 or k >= losses.sum():
        return _call(k, p, losses, ends, step, mean, variance, start)

    left = np.floor(k / step) * step
    weight = (k - left) / step
    first, start = _call(left, p, losses, ends, step, mean, variance, start)
    if weight < 1.0e-12:
        return first, start
    second, start = _call(left + step, p, losses, ends, step, mean, variance, start)
    return first + weight * (second - first), start


########################################################################################


def conditional_tranche_loss(k1, k2, default_probs, loss_amounts):
    """Conditional expected tranche loss as a fraction of tranche notional."""

    p = np.asarray(default_probs, dtype=float)
    losses = np.asarray(loss_amounts, dtype=float)
    if p.ndim != 1 or p.shape != losses.shape or not 0 <= k1 < k2 <= 1:
        raise FinError("Invalid loss vectors or tranche boundaries")
    if not np.all((p >= 0) & (p <= 1)) or not np.all((losses >= 0) & (losses <= 1)):
        raise FinError("Invalid conditional probabilities or losses")

    order = np.argsort(losses)
    return _conditional(float(k1), float(k2), p[order], losses[order])


@njit(cache=True)
def _conditional(k1, k2, p, losses):
    """Conditional tranche loss fraction. Losses must be in ascending order."""

    certain = losses[p == 1.0].sum()
    active = (p > 0.0) & (p < 1.0) & (losses > 0.0)
    losses = losses[active]
    p = p[active]
    width = k2 - k1

    if certain >= k2:
        return 1.0
    if certain + losses.sum() <= k1:
        return 0.0
    if len(losses) == 0:
        return float((certain - k1) / width)

    # End position of each run of equal losses
    ends = np.append(np.flatnonzero(losses[1:] != losses[:-1]) + 1, len(losses))
    step = losses[0] if len(ends) == 1 else 0.0

    mean, variance, _ = _moments(0.0, p, losses, ends)
    start = (0.0, mean, variance)

    lower, start = _excess(k1 - certain, p, losses, ends, step, mean, variance, start)
    upper, start = _excess(k2 - certain, p, losses, ends, step, mean, variance, start)
    return min(1.0, max(0.0, (lower - upper) / width))


########################################################################################


def gauss_tranche_surv_prob_saddlepoint(
    k1, k2, num_credits, survival_probs, recovery_rates, beta_vector, num_points=64
):
    """Use factor loadings beta (square roots of nonnegative asset correlations).

    Equal loss amounts use a lattice correction. Unequal amounts use a
    continuous approximation. Check sparse and concentrated pools by recursion.
    The number of points refers to standard-normal Gauss-Hermite quadrature.
    """

    if k1 == k2 == 0.0:
        return 0.0
    if not 0.0 <= k1 < k2 <= 1.0 or num_credits < 1 or num_points < 2:
        raise FinError("Invalid tranche or portfolio dimensions")

    q = np.asarray(survival_probs, dtype=float)
    r = np.asarray(recovery_rates, dtype=float)
    beta = np.asarray(beta_vector, dtype=float)

    for vector in (q, r, beta):
        if vector.shape != (num_credits,) or not np.isfinite(vector).all():
            raise FinError("Supply one finite input per credit")

    if np.any((q < 0) | (q > 1) | (r < 0) | (r > 1) | (abs(beta) >= 1)):
        raise FinError("Invalid survival, recovery or factor loading")

    loss = (1.0 - r) / num_credits
    if k1 == 0.0 and k2 >= loss.sum():
        return float(1.0 - (1.0 - q) @ loss / k2)
    if np.all(beta == 0.0):
        return 1.0 - conditional_tranche_loss(k1, k2, 1.0 - q, loss)

    threshold = -ndtri(q)
    residual = np.sqrt(1.0 - beta**2)
    factors, weights = _normal_rule(num_points)

    # Sort by loss so that equal losses are contiguous. Float strikes avoid a
    # second compilation when an integer 0 or 1 is passed.
    order = np.argsort(loss)
    return _integrate(
        float(k1),
        float(k2),
        threshold[order],
        beta[order],
        residual[order],
        loss[order],
        factors,
        weights,
    )


########################################################################################


@njit(cache=True)
def _integrate(k1, k2, threshold, beta, residual, loss, factors, weights):
    """Integrate conditional tranche losses over the common normal factor."""

    p = np.empty(len(beta))
    expected_loss = 0.0

    for j in range(len(factors)):
        for i in range(len(beta)):
            if i > 0 and threshold[i] == threshold[i - 1] and beta[i] == beta[i - 1]:
                p[i] = p[i - 1]
                continue
            x = (threshold[i] - beta[i] * factors[j]) / residual[i]
            p[i] = 0.5 * erfc(-x / sqrt(2.0))

        # The tranche loss cannot exceed the pool loss
        if weights[j] * (p @ loss) < 1.0e-18 * (k2 - k1):
            continue
        expected_loss += weights[j] * _conditional(k1, k2, p, loss)

    return min(1.0, max(0.0, 1.0 - expected_loss))