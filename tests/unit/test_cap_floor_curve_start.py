"""A cap or floor value depends on the forward discount factors from the
valuation date onwards, not on the date on which the curve starts."""

import numpy as np
import pytest

from financepy.market.curves.discount_curve import DiscountCurve
from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.market.curves.interpolator import InterpTypes
from financepy.models.bachelier import Bachelier
from financepy.models.black import Black
from financepy.models.black_shifted import BlackShifted
from financepy.models.hw_tree import HWTree
from financepy.models.sabr import SABR
from financepy.models.sabr_normal import NormalSABR
from financepy.models.sabr_shifted import SABRShifted
from financepy.products.rates.ibor_cap_floor import IborCapFloor
from financepy.utils.calendar import CalendarTypes
from financepy.utils.date import Date
from financepy.utils.day_count import DayCountTypes
from financepy.utils.frequency import FrequencyTypes
from financepy.utils.global_types import CapFloorTypes

CAP, FLOOR = CapFloorTypes.CAP, CapFloorTypes.FLOOR

# Worked examples with annual periods of 365 days, so the times are whole years
START_DT = Date(1, 1, 2025)
VALUE_DT = Date(1, 1, 2026)
NOTIONAL = 1_000_000.0

# The normal distribution of the library is a polynomial
TOL = 0.1


def annual_cap_floor(opt_type, strike, start_dt, maturity_dt):
    return IborCapFloor(
        start_dt, maturity_dt, opt_type, strike,
        freq_type=FrequencyTypes.ANNUAL, accrual_dc_type=DayCountTypes.THIRTY_E_360,
        notional=NOTIONAL, calendar_type=CalendarTypes.NONE,
    )


def one_caplet(opt_type, strike):
    """One period, which fixes one year and pays two years after VALUE_DT."""
    return annual_cap_floor(opt_type, strike, Date(1, 1, 2027), Date(1, 1, 2028))


def rising_curve(interp_type):
    """Starts on START_DT, with annual forward rates of 1%, 3% and 5%."""
    dts = [START_DT.add_years(i) for i in (1, 2, 3)]
    return DiscountCurve(START_DT, dts, np.cumprod([1 / 1.01, 1 / 1.03, 1 / 1.05]), interp_type)


def model_name(value):
    return None if isinstance(value, float) else type(value).__name__


# Flat 5% continuous curve, struck at the forward F = e^0.05 - 1 = 0.0512711,
# with P = e^-0.1 = 0.904837 for the payment and 2 N(0.1) - 1 = 0.0796557.
#   Black 20%:                    P x F x 0.0796557
#   1% shift:                     P x (F + 0.01) x 0.0796557
#   normal volatility 0.6%:       P x 0.006 / sqrt(2 pi)
#   Hull-White 1%, reversion 0.1: e^-0.05 (2 N(s / 2) - 1) with
#       s = 0.01 (1 - e^-0.1) / 0.1 sqrt((1 - e^-0.2) / 0.2) = 0.00905969
WORKED_VALUES = [
    (Black(0.2), 3695.39),
    (SABR(0.2, 1.0, 0.0, 0.0), 3695.39),
    (BlackShifted(0.2, 0.01), 4416.14),
    (SABRShifted(0.2, 1.0, 0.0, 0.0, 0.01), 4416.14),
    (Bachelier(0.006), 2165.87),
    (NormalSABR(0.006, 0.0, 0.0), 2165.87),
    (HWTree(0.01, 0.1), 3438.01),
]


@pytest.mark.parametrize("opt_type", [CAP, FLOOR], ids=["cap", "floor"])
@pytest.mark.parametrize("start_dt", [START_DT, VALUE_DT], ids=["earlier", "on_date"])
@pytest.mark.parametrize("model, expected", WORKED_VALUES, ids=model_name)
def test_worked_example_flat_curve(model, expected, start_dt, opt_type):
    curve = FlatDiscountCurve(start_dt, 0.05)
    value = one_caplet(opt_type, np.exp(0.05) - 1.0).value(VALUE_DT, curve, model)
    assert value == pytest.approx(expected, abs=TOL)


# Next to no volatility, so that each value is the discounted intrinsic value
LOW_VOL_MODELS = [
    Black(0.01),
    SABR(0.01, 1.0, 0.0, 0.0),
    BlackShifted(0.01, 0.01),
    SABRShifted(0.01, 1.0, 0.0, 0.0, 0.01),
    Bachelier(0.0001),
    NormalSABR(0.0001, 0.0, 0.0),
    HWTree(0.0001, 0.001),
]

INTERP_TYPES = [InterpTypes.FLAT_FWD_RATES, InterpTypes.LINEAR_ZERO_RATES]


@pytest.mark.parametrize("interp_type", INTERP_TYPES, ids=lambda t: t.name)
@pytest.mark.parametrize("model", LOW_VOL_MODELS, ids=model_name)
def test_worked_example_rising_curve(model, interp_type):
    """The rate fixes at 5%. With strikes of 4% and 6% the cap and the floor
    are worth 0.01 / (1.03 x 1.05) = 0.00924642 and the other one nothing."""
    curve = rising_curve(interp_type)

    for strike, cap_value, floor_value in ((0.04, 9246.42, 0.0), (0.06, 0.0, 9246.42)):
        cap = one_caplet(CAP, strike).value(VALUE_DT, curve, model)
        floor = one_caplet(FLOOR, strike).value(VALUE_DT, curve, model)
        assert cap == pytest.approx(cap_value, abs=TOL)
        assert floor == pytest.approx(floor_value, abs=TOL)


MODELS = [
    Black(0.2),
    SABR(0.04, 0.5, -0.2, 0.4),
    BlackShifted(0.2, 0.01),
    SABRShifted(0.04, 0.5, -0.2, 0.4, 0.01),
    Bachelier(0.007),
    NormalSABR(0.007, -0.2, 0.4),
    HWTree(0.01, 0.001),
]


@pytest.mark.parametrize("interp_type", INTERP_TYPES, ids=lambda t: t.name)
@pytest.mark.parametrize("model", MODELS, ids=model_name)
def test_cap_less_floor_is_the_swap(model, interp_type):
    """Two years from the valuation date, with rates of 3% and then 5%:
    (0.03 - strike) / 1.03 + (0.05 - strike) / (1.03 x 1.05)."""
    curve = rising_curve(interp_type)

    for strike in (0.02, 0.04):
        cap, floor = (
            annual_cap_floor(opt_type, strike, VALUE_DT, Date(1, 1, 2028)).value(VALUE_DT, curve, model)
            for opt_type in (CAP, FLOOR)
        )
        expected = NOTIONAL * ((0.03 - strike) / 1.03 + (0.05 - strike) / (1.03 * 1.05))
        assert cap - floor == pytest.approx(expected, abs=TOL)


# The same forward discount factors in a curve that starts a year earlier. The
# forward rates are flat between the knots, so they agree on every date.
KNOT_DTS = [Date(4, 3, 2024).add_tenor(t) for t in ("6M", "1Y", "2Y", "3Y", "5Y", "10Y")]
KNOT_YEARS = np.array([dt - Date(4, 3, 2024) for dt in KNOT_DTS]) / 365.0
ZERO_RATES = np.array([0.015, 0.018, 0.025, 0.030, 0.037, 0.045])


@pytest.mark.parametrize("opt_type", [CAP, FLOOR], ids=["cap", "floor"])
@pytest.mark.parametrize(
    "curve_dc_type", [DayCountTypes.ACT_365F, DayCountTypes.ACT_360], ids=lambda dc: dc.name
)
@pytest.mark.parametrize(
    "start_dt, last_fixing",
    [(Date(16, 1, 2024), 0.034), (Date(16, 1, 2024), 0.014), (Date(4, 6, 2024), None)],
    ids=["fixed_high", "fixed_low", "forward_start"],
)
@pytest.mark.parametrize("model", MODELS, ids=model_name)
def test_value_does_not_depend_on_the_curve_start(model, start_dt, last_fixing, curve_dc_type, opt_type):
    value_dt = Date(4, 3, 2024)
    dfs = np.exp(-ZERO_RATES * KNOT_YEARS)

    on_date = DiscountCurve(value_dt, KNOT_DTS, dfs, curve_dc_type=curve_dc_type)
    earlier = DiscountCurve(
        Date(4, 3, 2023), [value_dt] + KNOT_DTS, 0.96 * np.append(1.0, dfs), curve_dc_type=curve_dc_type
    )

    cap_floor = IborCapFloor(start_dt, start_dt.add_tenor("5Y"), opt_type, 0.025, last_fixing)

    def results(curve):
        value = cap_floor.value(value_dt, curve, model)
        return value, [
            np.array(column, dtype=float)
            for column in (
                cap_floor.caplet_floorlet_values,
                cap_floor.caplet_floorlet_intrinsic,
                cap_floor.caplet_floorlet_dfs,
                cap_floor.caplet_floorlet_fwd_rates,
                cap_floor.cap_floor_pv,
            )
        ]

    expected, expected_columns = results(on_date)
    value, columns = results(earlier)

    assert expected > 1000.0
    assert value == pytest.approx(expected, rel=1e-7)
    for column, expected_column in zip(columns, expected_columns):
        assert column == pytest.approx(expected_column, rel=1e-7, abs=1e-7)
