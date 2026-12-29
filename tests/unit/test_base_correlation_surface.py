"""Reprice synthetic quotes generated directly with the native tranche pricer."""

from types import SimpleNamespace
from financepy.market.correlation import base_correlation_surface as bc
import numpy as np
import pytest

from financepy.market.correlation.base_correlation_surface import BaseCorrelationSurface
from financepy.products.credit.cds_tranche import CDSTranche
from financepy.utils.date import Date
from financepy.utils.error import FinError

from .helpers import build_ibor_curve, load_hetero_spread_curves


@pytest.fixture(scope="module")
def market():
    dt = Date(2, 3, 2007)
    curves = load_hetero_spread_curves(dt, build_ibor_curve(dt.add_days(-1)))
    return dt, curves, [Date(20, 12, 2009), Date(20, 12, 2011)]


@pytest.fixture(scope="module")
def fitted(market):
    dt, curves, dates = market
    strikes = [0.03, 0.07, 1.0]
    target = [[0.20, 0.32], [0.25, 0.37]]
    coupons = np.full((2, 3), 0.01)
    upfronts = np.zeros_like(coupons)
    for i, maturity in enumerate(dates):
        rho = [0.0, *target[i], 0.0]
        for j, k in enumerate(strikes):
            trade = CDSTranche(dt, maturity, strikes[j - 1] if j else 0.0, k)
            pv = trade.value_bc(dt, curves, 0.0, 0.01, rho[j], rho[j + 1], 64)
            if j == 1:
                coupons[i, j] = pv[3]
            else:
                upfronts[i, j] = pv[0] / trade.notional
    upfronts[:, -1] += [0.001, -0.002]
    surface = BaseCorrelationSurface(*market, strikes, coupons, upfronts)
    return surface, target


def test_surface(fitted, capsys):
    surface, target = fitted
    np.testing.assert_array_equal(surface.strikes, [0.03, 0.07])
    np.testing.assert_allclose(surface.correlations, target, atol=1e-7, rtol=0)
    expected = [[0, 0, 0.001], [0, 0, -0.002]]
    for verbose in (False, True):
        errors = surface.check_calibration(verbose)
        np.testing.assert_allclose(errors, expected, atol=1e-8, rtol=0)
        assert bool(capsys.readouterr().out) == verbose


def test_grid_nodes(fitted, market):
    surface, target = fitted
    for dt, row in zip(market[2], target):
        for k, expected in zip([0.03, 0.07], row):
            actual = surface.correlation_from_strike_dt(k, dt)
            assert actual == pytest.approx(expected, abs=1e-7)


@pytest.mark.parametrize("k,days,expected", [
    (0.04, 0, 0.23),       # strike only
    (0.03, 146, 0.21),     # 20% of the 730-day interval
    (0.04, 146, 0.24),     # 25% across strikes and 20% through time
    (0.05, 365, 0.285),
    (0.06, 730, 0.34),
])
def test_interpolation(fitted, market, k, days, expected):
    surface, _ = fitted
    dt = market[2][0].add_days(days)
    assert surface.correlation_from_strike_dt(k, dt) == pytest.approx(
        expected, abs=1e-7
    )


@pytest.mark.parametrize("k,days", [
    (0.029, 0), (0.071, 730), (1.0, 0), (np.nan, 0), (0.05, -1), (0.05, 731),
])
def test_no_extrapolation(fitted, market, k, days):
    surface, _ = fitted
    with pytest.raises(FinError, match="Outside"):
        surface.correlation_from_strike_dt(k, market[2][0].add_days(days))


def test_single_node_par_coupon(market):
    """Use a forward step-in, non-default quadrature and no upfront matrix."""
    dt, curves, dates = market
    step = dt.add_days(7)
    trade = CDSTranche(step, dates[0], 0.0, 0.03)
    coupon = trade.value_bc(dt, curves, 0.0, 0.01, 0.0, 0.25, 48)[3]
    surface = BaseCorrelationSurface(
        dt, curves, dates[:1], [0.03], [[coupon]], step_in_dt=step, num_points=48
    )
    np.testing.assert_array_equal(surface.upfronts, [[0.0]])
    np.testing.assert_allclose(surface.correlations, [[0.25]], atol=1e-7, rtol=0)
    np.testing.assert_allclose(surface.check_calibration(), [[0.0]], atol=1e-8)


@pytest.mark.parametrize("strikes", [
    [], [0.0], [-0.01], [0.07, 0.03], [0.03, 0.03], [0.03, 0.030000001],
    [0.80], [1.0], [1.01], [np.nan], [np.inf], [[0.03]],
])
def test_invalid_detachments(market, strikes):
    with pytest.raises(FinError, match="detachments|maximum portfolio loss"):
        BaseCorrelationSurface(*market, strikes, np.zeros((2, len(strikes))))


def test_maximum_loss_boundary(market):
    max_loss = 1 - market[1][0].recovery_rate
    with pytest.raises(FinError, match="maximum portfolio loss"):
        BaseCorrelationSurface(*market, [max_loss], np.zeros((2, 1)))


def test_no_bracket(market):
    with pytest.raises(FinError, match="bracket"):
        BaseCorrelationSurface(*market, [0.03], [[0.0], [0.0]], [[1.5], [1.5]])


# Minimal inputs isolate validation and solver errors from pricing.
TODAY = Date(2, 3, 2007)
FIRST = TODAY.add_days(100)
LAST = TODAY.add_days(500)


def issuer(rate=0.4):
    return SimpleNamespace(recovery_rate=rate)


def build(**changes):
    args = dict(value_dt=TODAY, issuer_curves=[issuer()],
                maturity_dts=[FIRST, LAST], detachments=[.03, .07, 1.],
                running_cpns=np.full((2, 3), .01))
    args.update(changes)
    return BaseCorrelationSurface(**args)


@pytest.mark.parametrize("changes,message", [
    (dict(issuer_curves=[]), "required"),
    (dict(maturity_dts=[]), "required"),
    (dict(step_in_dt=TODAY.add_days(-1)), "step-in"),
    (dict(step_in_dt=FIRST), "step-in"),
    (dict(maturity_dts=[TODAY]), "step-in"),
    (dict(maturity_dts=[FIRST, FIRST]), "increasing"),
    (dict(maturity_dts=[LAST, FIRST]), "increasing"),
    (dict(num_points=7), "integration"),
    (dict(num_points=8.5), "integration"),
    (dict(tol=0), "tolerance"),
    (dict(tol=1), "tolerance"),
    (dict(tol=np.nan), "tolerance"),
    (dict(issuer_curves=[issuer(), issuer(.3)]), "recovery"),
    (dict(issuer_curves=[issuer(-.1)]), "recovery"),
    (dict(issuer_curves=[issuer(1)]), "recovery"),
    (dict(running_cpns=[.01]), "shape"),
    (dict(upfronts=[[0]]), "shape"),
    (dict(upfronts=np.full((2, 3), np.inf)), "finite"),
    (dict(running_cpns=np.full((2, 3), np.nan)), "finite"),
    (dict(running_cpns=np.full((2, 3), -.01)), "Negative"),
])
def test_invalid_inputs(changes, message):
    with pytest.raises(FinError, match=message):
        build(**changes)


def solve(fn, tol=1e-8):
    tranche = SimpleNamespace(k1=0, k2=.03, maturity_dt=FIRST)
    return bc._solve_to_horizon([tranche], lambda j, lo, hi: fn(hi), tol)


@pytest.mark.parametrize("root", [0., .123, .999])
def test_solver_roots(root):
    assert solve(lambda x: x - root) == pytest.approx([root])


@pytest.mark.parametrize("fn", [
    lambda x: 0., lambda x: np.nan, lambda x: np.inf, lambda x: x * 1e-10,
])
def test_unidentifiable(fn):
    with pytest.raises(FinError, match="not identifiable"):
        solve(fn)


@pytest.mark.parametrize("error", [RuntimeError, ValueError])
def test_solver_failure(monkeypatch, error):
    def fail(*args, **kwargs):
        raise error()
    monkeypatch.setattr(bc, "brentq", fail)
    with pytest.raises(FinError, match="root search failed") as caught:
        solve(lambda x: x - .3)
    assert isinstance(caught.value.__cause__, error)


def test_repricing_guard(monkeypatch):
    monkeypatch.setattr(bc, "brentq", lambda *args, **kwargs: .4)
    with pytest.raises(FinError, match="repricing error"):
        solve(lambda x: x - .3)

