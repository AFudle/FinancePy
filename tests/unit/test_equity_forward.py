# Copyright (C) 2018, 2019, 2020 Dominic O'Kane

import math

import pytest

from financepy.market.curves.discount_curve import DiscountCurve
from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.utils.global_types import LongShortTypes
from financepy.utils.date import Date
from financepy.products.equity.equity_forward import EquityForward
from financepy.products.equity.equity_quanto_forward import EquityQuantoForward

########################################################################################


def test_equity_forward():

    value_dt = Date(13, 2, 2018)
    expiry_dt = value_dt.add_months(12)

    stock_price = 130.0
    forward_price = 125.0  # Locked
    discount_rate = 0.05
    dividend_rate = 0.02

    expiry_dt = value_dt.add_months(12)
    notional = 100.0

    discount_curve = FlatDiscountCurve(value_dt, discount_rate)
    dividend_curve = FlatDiscountCurve(value_dt, dividend_rate)

    equity_forward = EquityForward(
        expiry_dt, forward_price, notional, LongShortTypes.LONG
    )

    fwd_price = equity_forward.forward(
        value_dt, stock_price, discount_curve, dividend_curve
    )

    fwd_value = equity_forward.value(
        value_dt, stock_price, discount_curve, dividend_curve
    )

    assert round(fwd_price, 4) == 133.9591
    assert round(fwd_value, 4) == 852.2149


def test_equity_forward_after_curve_anchor():
    anchor_dt = Date(1, 1, 2024)
    value_dt = Date(1, 1, 2025)
    expiry_dt = Date(1, 1, 2026)
    dates = [value_dt, expiry_dt]
    discount = DiscountCurve(anchor_dt, dates, [0.94, 0.90])
    dividend = DiscountCurve(anchor_dt, dates, [0.99, 0.97])
    contract = EquityForward(expiry_dt, 98.0, 10.0)

    # Replicate the long forward with prepaid stock and a loan for the strike.
    prepaid = 100.0 * 0.97 / 0.99
    df = 0.90 / 0.94
    args = (value_dt, 100.0, discount, dividend)
    assert contract.forward(*args) == pytest.approx(prepaid / df)
    assert contract.value(*args) == pytest.approx(10.0 * (prepaid - 98.0 * df))

    at_expiry = (expiry_dt, 100.0, discount, dividend)
    assert contract.forward(*at_expiry) == pytest.approx(100.0)
    assert contract.value(*at_expiry) == pytest.approx(20.0)


def test_quanto_forward_after_curve_anchor():
    anchor_dt = Date(1, 1, 2024)
    value_dt = Date(1, 1, 2025)
    expiry_dt = Date(1, 1, 2026)
    dates = [value_dt, expiry_dt]
    domestic = DiscountCurve(anchor_dt, dates, [0.96, 0.93])
    foreign = DiscountCurve(anchor_dt, dates, [0.94, 0.90])
    dividend = DiscountCurve(anchor_dt, dates, [0.99, 0.97])
    contract = EquityQuantoForward(expiry_dt, 98.0, 10.0)

    # One year of foreign carry and quanto adjustment, discounted domestically.
    inputs = (foreign, dividend, 0.25, 0.10, 0.4)
    fair = 100.0 * (0.97 / 0.99) / (0.90 / 0.94) * math.exp(-0.01)
    pv = 10.0 * (fair - 98.0) * 0.93 / 0.96
    assert contract.forward(value_dt, 100.0, *inputs) == pytest.approx(fair)
    assert contract.value(value_dt, 100.0, domestic, *inputs) == pytest.approx(pv)
    assert contract.forward(expiry_dt, 100.0, *inputs) == pytest.approx(100.0)
    assert contract.value(expiry_dt, 100.0, domestic, *inputs) == pytest.approx(20.0)
