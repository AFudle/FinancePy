"""Bermudan swaptions by least squares Monte Carlo in the two-factor Gaussian model."""

import numpy as np
import pytest

from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.models.g2pp import G2PlusPlus
from financepy.models.hw_tree import HWTree
from financepy.products.rates.ibor_bermudan_swaption import IborBermudanSwaption
from financepy.utils.calendar import BusDayAdjustTypes, CalendarTypes
from financepy.utils.date import Date
from financepy.utils.day_count import DayCountTypes
from financepy.utils.error import FinError
from financepy.utils.frequency import FrequencyTypes
from financepy.utils.global_types import ExerciseTypes, SwapTypes

value_dt = Date(1, 1, 2011)
curve = FlatDiscountCurve(value_dt, 0.04, FrequencyTypes.CONTINUOUS, DayCountTypes.ACT_365F)

PAY, RECEIVE = SwapTypes.PAY, SwapTypes.RECEIVE
EUROPEAN, BERMUDAN = ExerciseTypes.EUROPEAN, ExerciseTypes.BERMUDAN

########################################################################################


def _swaption(swap_type, exercise_type, start=1, end=6, cpn=0.04):
    return IborBermudanSwaption(
        value_dt,
        value_dt.add_years(start),
        value_dt.add_years(end),
        swap_type,
        exercise_type,
        cpn,
        FrequencyTypes.SEMI_ANNUAL,
        DayCountTypes.ACT_365F,
        calendar_type=CalendarTypes.NONE,
        bus_day_adjust_type=BusDayAdjustTypes.NONE,
    )


########################################################################################

# QuantLib 1.44.1 on the same dates. European: G2SwaptionEngine, a one-dimensional
# integral. Bermudan: FdG2SwaptionEngine with 150 time steps on a grid of 300 x 300.
QUANTLIB = [
    # a, sigma, b, eta, rho, start, end, cpn, swap type, European, Bermudan
    ((0.5, 0.015, 0.05, 0.012, -0.7), (1, 6, 0.04), PAY, 14846.2, 21987.8),
    ((0.5, 0.015, 0.05, 0.012, -0.7), (1, 6, 0.04), RECEIVE, 13106.8, 20196.4),
    ((0.8, 0.02, 0.02, 0.01, -0.9), (2, 10, 0.045), PAY, 15395.4, 26168.6),
    ((0.8, 0.02, 0.02, 0.01, -0.9), (2, 10, 0.045), RECEIVE, 44172.3, 51394.0),
    ((0.1, 0.01, 0.3, 0.01, 0.5), (2, 10, 0.045), PAY, 17938.6, 36739.0),
    ((0.1, 0.01, 0.3, 0.01, 0.5), (2, 10, 0.045), RECEIVE, 46715.5, 62990.1),
]


@pytest.mark.parametrize("params, terms, swap_type, european, bermudan", QUANTLIB)
def test_two_factors_against_quantlib(params, terms, swap_type, european, bermudan):

    model = G2PlusPlus(*params)

    for exercise_type, expected in ((EUROPEAN, european), (BERMUDAN, bermudan)):
        swaption = _swaption(swap_type, exercise_type, *terms)
        result = swaption.value_mc(value_dt, curve, model, num_paths=200000)

        assert result.std_err < 0.004 * expected
        assert abs(result.value - expected) < 3.0 * result.std_err


########################################################################################


@pytest.mark.parametrize("swap_type", [PAY, RECEIVE])
@pytest.mark.parametrize("exercise_type", [EUROPEAN, BERMUDAN])
def test_one_factor_against_hull_white_tree(swap_type, exercise_type):

    a, sigma = 0.05, 0.01
    swaption = _swaption(swap_type, exercise_type)
    tree_value = swaption.value(value_dt, curve, HWTree(sigma, a, 500))

    # Either factor on its own is the Hull-White model
    for model in (G2PlusPlus(a, sigma, 0.3, 0.0, 0.0), G2PlusPlus(0.3, 0.0, a, sigma, 0.0)):
        result = swaption.value_mc(value_dt, curve, model, num_paths=200000)
        assert abs(result.value - tree_value) < 3.0 * result.std_err + 0.001 * tree_value

    # So are two factors with the same speed that always move together
    model = G2PlusPlus(a, 0.4 * sigma, a, 0.6 * sigma, 1.0)
    result = swaption.value_mc(value_dt, curve, model, num_paths=200000)
    assert abs(result.value - tree_value) < 3.0 * result.std_err + 0.001 * tree_value


########################################################################################


def test_payer_less_receiver_is_the_forward_swap():

    model = G2PlusPlus(0.5, 0.015, 0.05, 0.012, -0.7)
    payer = _swaption(PAY, EUROPEAN, cpn=0.03)
    receiver = _swaption(RECEIVE, EUROPEAN, cpn=0.03)

    # Same seed and so the same paths
    pay = payer.value_mc(value_dt, curve, model, num_paths=200000)
    rec = receiver.value_mc(value_dt, curve, model, num_paths=200000)

    fixed_leg = payer.underlying_swap.fixed_leg
    dfs = np.array([curve.df(dt) for dt in fixed_leg.payment_dts])
    forward_swap = (
        1e6 * (curve.df(payer.exercise_dt) - dfs[-1]) - np.array(fixed_leg.payments) @ dfs
    )

    # The antithetic paths leave only the convexity of the swap value as noise
    assert pay.value - rec.value == pytest.approx(forward_swap, rel=2e-3)


########################################################################################


@pytest.mark.parametrize("cpn", [0.03, 0.05])
def test_without_volatility_exercise_is_at_the_best_date(cpn):

    model = G2PlusPlus(0.1, 0.0, 0.2, 0.0, 0.0)

    for swap_type, sign in ((PAY, 1.0), (RECEIVE, -1.0)):
        swaption = _swaption(swap_type, BERMUDAN, cpn=cpn)
        result = swaption.value_mc(value_dt, curve, model, num_paths=100)

        payment_dts = swaption.underlying_swap.fixed_leg.payment_dts
        pvs = [
            curve.df(dt) * payment
            for dt, payment in zip(payment_dts, swaption.underlying_swap.fixed_leg.payments)
        ]
        starts = [swaption.exercise_dt] + payment_dts[:-1]
        swap_values = [
            1e6 * (curve.df(start) - curve.df(payment_dts[-1])) - sum(pvs[i:])
            for i, start in enumerate(starts)
        ]
        best = max(max(sign * value for value in swap_values), 0.0)

        assert result.value == pytest.approx(best, abs=1e-6)
        assert result.std_err == pytest.approx(0.0, abs=1e-6)


########################################################################################


def test_exercise_on_the_valuation_date():

    model = G2PlusPlus(0.5, 0.015, 0.05, 0.012, -0.7)

    def values(cpn):
        results = [
            _swaption(RECEIVE, exercise_type, 0, 5, cpn).value_mc(value_dt, curve, model)
            for exercise_type in (EUROPEAN, BERMUDAN)
        ]
        assert results[0].std_err == pytest.approx(0.0, abs=1e-6)
        return [result.value for result in results]

    # Far in the money it is best to exercise now, near the money to wait
    now, later = values(0.05)
    assert later == pytest.approx(now, rel=1e-9)

    now, later = values(0.041)
    assert now > 0.0 and later > 2.0 * now


########################################################################################


def test_seed_and_number_of_paths():

    model = G2PlusPlus(0.5, 0.015, 0.05, 0.012, -0.7)
    swaption = _swaption(PAY, BERMUDAN)

    np.random.seed(1)
    expected_draw = np.random.random()
    np.random.seed(1)
    first = swaption.value_mc(value_dt, curve, model, num_paths=1000, seed=7)
    assert np.random.random() == expected_draw

    assert swaption.value_mc(value_dt, curve, model, num_paths=1000, seed=7) == first
    assert swaption.value_mc(value_dt, curve, model, num_paths=1000, seed=8) != first
    # An odd number is rounded up, as the paths come in pairs
    assert swaption.value_mc(value_dt, curve, model, num_paths=999, seed=7) == first

    many = swaption.value_mc(value_dt, curve, model, num_paths=16000, seed=7)
    assert many.std_err == pytest.approx(first.std_err / 4.0, rel=0.2)


########################################################################################


def test_invalid_inputs():

    model = G2PlusPlus(0.5, 0.015, 0.05, 0.012, -0.7)
    swaption = _swaption(PAY, BERMUDAN)

    with pytest.raises(FinError, match="G2PlusPlus"):
        swaption.value_mc(value_dt, curve, HWTree(0.01, 0.05, 100))

    with pytest.raises(FinError, match="paths"):
        swaption.value_mc(value_dt, curve, model, num_paths=2)

    with pytest.raises(FinError, match="degree"):
        swaption.value_mc(value_dt, curve, model, poly_degree=-1)


########################################################################################
