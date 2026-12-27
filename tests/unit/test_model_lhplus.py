# Copyright (C) 2018, 2019, 2020 Dominic O'Kane

import numpy as np
import pytest
from scipy.stats import norm

from financepy.models.gauss_copula_lhplus import LHPlusModel

# p, r, h, beta, p0, r0, h0, beta_0
NO_EXTRA_ASSET = (0.05, 0.4, 1.0, 0.5, 0.05, 0.4, 0.0, 0.5)
SMALL_EXTRA_ASSET = (0.05, 0.4, 0.99, 0.5, 0.08, 0.4, 0.01, 0.6)
LARGE_EXTRA_ASSET = (0.05, 0.4, 0.9, 0.3, 0.2, 0.2, 0.1, 0.2)

PORTFOLIOS = [NO_EXTRA_ASSET, SMALL_EXTRA_ASSET, LARGE_EXTRA_ASSET]

########################################################################################


def integrate_over_factor(params, func):
    """Expected value of func(loss), conditioning on the market factor. Given the
    factor, the loss of the large portfolio is known and the extra asset either
    defaults or survives."""

    p, r, h, beta, p0, r0, h0, beta_0 = params

    z = np.linspace(-9.0, 9.0, 200_001)
    weights = norm.pdf(z) * (z[1] - z[0])

    loss = norm.cdf((norm.ppf(p) - beta * z) / np.sqrt(1.0 - beta**2))
    loss = loss * (1.0 - r) * h
    q0 = norm.cdf((norm.ppf(p0) - beta_0 * z) / np.sqrt(1.0 - beta_0**2))

    values = q0 * func(loss + (1.0 - r0) * h0) + (1.0 - q0) * func(loss)
    return np.sum(values * weights)


########################################################################################


@pytest.mark.parametrize("params", PORTFOLIOS)
@pytest.mark.parametrize("k", [0.001, 0.004, 0.02, 0.07, 0.1])
def test_prob_loss_gt_k(params, k):
    """This includes losses below that of the extra asset on its own, which is
    0.006 for the small one and 0.08 for the large one."""

    expected = integrate_over_factor(params, lambda loss: loss > k)
    assert LHPlusModel(*params).prob_loss_gt_k(k) == pytest.approx(expected, abs=1e-4)


########################################################################################


@pytest.mark.parametrize("params", PORTFOLIOS)
@pytest.mark.parametrize("k1, k2", [(0.0, 0.03), (0.03, 0.07), (0.07, 0.1)])
def test_tranche_survival_prob(params, k1, k2):

    def tranche_loss(loss):
        return (np.minimum(loss, k2) - np.minimum(loss, k1)) / (k2 - k1)

    expected = 1.0 - integrate_over_factor(params, tranche_loss)
    actual = LHPlusModel(*params).tranche_survival_prob(k1, k2)
    assert actual == pytest.approx(expected, abs=2e-4)
