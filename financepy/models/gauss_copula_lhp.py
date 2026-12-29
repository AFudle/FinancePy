# Copyright (C) 2018, 2019, 2020 Dominic O'Kane

from numba import njit
import numpy as np


from ..utils.math import normcdf
from ..utils.math import normpdf, norminvcdf, M
from ..utils.error import FinError

########################################################################################


from typing import Sequence


@njit(fastmath=True, cache=True)
def _check_beta(beta: float) -> float:
    """Magnitude of beta, floored so it can be divided by. The common factor is
    symmetric, so the loss distribution depends only on the size of beta."""

    beta = abs(beta)

    if beta > 1.0:
        raise FinError("Beta > 100%")

    return max(beta, 1e-10)


########################################################################################


@njit(fastmath=True, cache=True)
def tranche_surv_prob_lhp(
    k1: float,
    k2: float,
    num_credits: int,
    survival_probs: Sequence[float],
    recovery_rates: Sequence[float],
    beta: float
) -> float:
    """Get the approximated tranche survival probability of a portfolio of
    credits in the one-factor GC model using the large portfolio limit which
    assumes a homogenous portfolio with an infinite number of credits. This
    approach is very fast but not so as accurate as the adjusted binomial."""

    if k1 == 0.0 and k2 == 0.0:
        return 0.0

    if k1 >= k2:
        raise FinError("k_1 >= k_2")

    if num_credits <= 0:
        raise FinError("Number of credits must be positive")

    beta = _check_beta(beta)

    p = 0.0
    portfolio_el = 0.0
    for i_credit in range(0, num_credits):
        pd = 1.0 - survival_probs[i_credit]
        p += pd
        portfolio_el += pd * (1.0 - recovery_rates[i_credit])

    if p == 0.0:
        return 1.0

    p = p / num_credits
    portfolio_el = portfolio_el / num_credits

    recovery = 1.0 - portfolio_el / p
    lgd = 1.0 - recovery

    # Tranche above maximum portfolio loss.
    if k1 >= lgd:
        return 1.0

    # Super-senior tranche.
    if k2 >= lgd:

        tranche_el = exp_max_lk(
            k1, p, recovery, beta
        )

    else:

        elk1 = exp_min_lk(
            k1, p, recovery, 1.0, beta
        )

        elk2 = exp_min_lk(
            k2, p, recovery, 1.0, beta
        )

        tranche_el = elk2 - elk1

    value = 1.0 - tranche_el / (k2 - k1)

    return min(max(value, 0.0), 1.0)


########################################################################################

@njit(fastmath=True, cache=True)
def exp_max_lk(
    k: float,
    p: float,
    r: float,
    beta: float,
) -> float:
    """Expected excess portfolio loss E[max(L-K, 0)]."""

    lgd = 1.0 - r
    beta = abs(beta)

    if beta > 1.0:
        raise FinError("Beta > 100%")

    if p == 0.0 or k >= lgd:
        return 0.0

    if k == 0.0:
        return p * lgd

    if p == 1.0:
        return lgd - k

    if beta < 1e-10:
        return max(p * lgd - k, 0.0)

    if beta == 1.0:
        return p * (lgd - k)

    c = norminvcdf(p)

    a = (
        c - np.sqrt(1.0 - beta * beta)
        * norminvcdf(k / lgd)
    ) / beta

    el = lgd * M(c, a, beta) - k * normcdf(a)

    return max(el, 0.0)

########################################################################################


@njit(fastmath=True, cache=True)
def portfolio_cdf_lhp(
    k: float,
    num_credits: int,
    qvector: Sequence[float],
    recovery_rates: Sequence[float],
    beta: float
) -> float:
    """Probability that the large homogeneous portfolio loss is at most k."""

    if num_credits <= 0:
        raise FinError("Number of credits must be positive")

    beta = _check_beta(beta)

    if k < 0.0:
        return 0.0

    p = 0.0
    portfolio_el = 0.0

    for j in range(0, num_credits):
        p += 1.0 - qvector[j]
        portfolio_el += (1.0 - recovery_rates[j]) * (1 - qvector[j])

    p = p / num_credits
    portfolio_el /= num_credits

    # No defaults, so the loss is zero with certainty
    if p == 0.0:
        return 1.0

    recovery = 1.0 - portfolio_el / p

    if k >= (1.0 - recovery):
        return 1.0

    if p == 1.0:
        return 0.0

    # Some loss is certain unless all credits default together
    if k == 0.0 and beta < 1.0:
        return 0.0

    c = norminvcdf(p)
    arga = k / (1.0 - recovery)
    a = 1.0 / beta * (c - np.sqrt(1.0 - beta * beta) * norminvcdf(arga))
    return normcdf(-a)


########################################################################################


@njit(fastmath=True, cache=True)
def exp_min_lk(
    k: float,
    p: float,
    r: float,
    n: float,
    beta: float
) -> float:
    """Expected capped portfolio loss E[min(L, K)]."""

    beta = _check_beta(beta)

    if p == 0.0:
        return 0.0

    if k == 0.0:
        return 0.0

    if k >= (1.0 - r):
        return p * (1.0 - r)

    if p == 1.0:
        return k

    c = norminvcdf(p)
    arga = k / (1.0 - r) / n

    a = 1.0 / beta * (c - np.sqrt(1.0 - beta * beta) * norminvcdf(arga))
    el1 = (1.0 - r) * M(c, -a, -beta) + k * normcdf(a)
    return el1


########################################################################################


@njit(fastmath=True, cache=True)
def lhp_density(
    k: float,
    p: float,
    r: float,
    beta: float
) -> float:

    beta = _check_beta(beta)

    if beta > 0.99999:
        raise FinError("Beta is greater than 0.99999")

    # The loss is certain, so there is no density
    if p == 0.0 or p == 1.0:
        return 0.0

    if k == 0.0:
        return 0.0

    if k >= (1 - r):
        return 0.0

    c = norminvcdf(p)
    arga = k / (1.0 - r)

    dk = min(0.0000001, 0.5 * (1.0 - r - k))

    a = 1.0 / beta * (c - np.sqrt(1.0 - beta * beta) * norminvcdf(arga))
    term1 = normcdf(a)

    arga = (k + dk) / (1.0 - r)
    a = 1.0 / beta * (c - np.sqrt(1.0 - beta * beta) * norminvcdf(arga))

    term2 = normcdf(a)
    rho = -(term2 - term1) / dk

    return rho


########################################################################################


@njit(fastmath=True, cache=True)
def lhp_analytical_density_base_corr(
    k: float,
    p: float,
    r: float,
    beta: float,
    dbeta_dk: float
) -> float:

    # Work with the magnitude of beta, whose slope has the matching sign
    if beta < 0.0:
        dbeta_dk = -dbeta_dk

    beta = _check_beta(beta)

    if beta > 0.99999:
        raise FinError("Beta is greater than 0.99999")

    # The loss is certain, so there is no density
    if p == 0.0 or p == 1.0:
        return 0.0

    if k == 0.0:
        return 0.0

    if k >= (1.0 - r):
        return 0.0

    c = norminvcdf(p)
    arga = k / (1.0 - r)
    root_1_minus_beta_sqd = np.sqrt(1.0 - beta * beta)
    a = 1.0 / beta * (c - root_1_minus_beta_sqd * norminvcdf(arga))

    da_dk = -c / beta / beta * dbeta_dk
    da_dk = da_dk + (
        1.0 / root_1_minus_beta_sqd + root_1_minus_beta_sqd / beta / beta
    ) * dbeta_dk * norminvcdf(arga)
    da_dk = da_dk - np.sqrt(1.0 - beta * beta) / beta / normpdf(
        norminvcdf(k / (1.0 - r))
    ) / (1.0 - r)

    rho = -normpdf(a) * da_dk

    return rho


########################################################################################


@njit(fastmath=True, cache=True)
def lhp_analytical_density(
    k: float,
    p: float,
    r: float,
    beta: float
) -> float:

    beta = _check_beta(beta)

    if beta > 0.99999:
        raise FinError("Beta is greater than 0.99999")

    # The loss is certain, so there is no density
    if p == 0.0 or p == 1.0:
        return 0.0

    if k == 0:
        return 0.0

    if k >= (1.0 - r):
        return 0.0

    c = norminvcdf(p)
    arga = k / (1.0 - r)
    a = 1.0 / beta * (c - np.sqrt(1.0 - beta * beta) * norminvcdf(arga))
    da_dk = (
        -np.sqrt(1.0 - beta * beta)
        / beta
        / normpdf(norminvcdf(k / (1.0 - r)))
        / (1.0 - r)
    )
    rho = -normpdf(a) * da_dk

    return rho


########################################################################################


@njit(fastmath=True, cache=True)
def prob_l_greater_than_k(
    k: float,
    p: float,
    r: float,
    beta: float
) -> float:
    """Probability that the large homogeneous portfolio loss exceeds k, for a
    default probability p, recovery rate r and one-factor correlation beta.
    This is one minus the loss distribution function portfolio_cdf_lhp."""

    beta = _check_beta(beta)

    if k < 0.0:
        return 1.0

    if p == 0.0 or k >= (1.0 - r):
        return 0.0

    if p == 1.0:
        return 1.0

    # Some loss is certain unless all credits default together
    if k == 0.0 and beta < 1.0:
        return 1.0

    c = norminvcdf(p)
    arga = k / (1.0 - r)
    a = (1.0 / beta) * (c - np.sqrt(1.0 - beta * beta) * norminvcdf(arga))
    prob = normcdf(a)
    return prob