"""Compound correlation tests. Run inside the FinancePy unit-test package."""

from types import SimpleNamespace

import numpy as np
import pytest

from financepy.market.correlation.compound_correlation_surface import (
    CompoundCorrelationSurface, _roots,
)
from financepy.products.credit.cds_tranche import CDSTranche
from financepy.utils.date import Date
from financepy.utils.error import FinError

from .helpers import build_ibor_curve, load_hetero_spread_curves


TODAY = Date(2, 3, 2007)
FIRST = Date(20, 12, 2009)
LAST = Date(20, 12, 2011)
TARGET = np.array([[0.215, 0.315], [0.415, 0.515]])


@pytest.fixture(scope="module")
def fitted():
    """Generate off-grid quotes using equal endpoint correlations."""
    curves = load_hetero_spread_curves(TODAY, build_ibor_curve(TODAY.add_days(-1)))
    dates = [FIRST, LAST]
    strikes = [0.03, 1.0]
    coupons = np.full((2, 2), 0.01)
    upfronts = np.zeros_like(coupons)
    step = TODAY.add_days(1)
    for i, dt in enumerate(dates):
        for j, k2 in enumerate(strikes):
            k1 = strikes[j - 1] if j else 0.0
            trade = CDSTranche(step, dt, k1, k2, long_protect=True)
            rho = TARGET[i, j]
            pv = trade.value_bc(TODAY, curves, 0.0, coupons[i, j], rho, rho, 64)
            if j == 0:
                upfronts[i, j] = pv[0] / trade.notional
            else:
                coupons[i, j] = pv[3]
    return CompoundCorrelationSurface(
        TODAY, curves, dates, strikes, coupons, upfronts, step_in_dt=step,
        grid_size=10, max_corr=0.9, strict=True,
    )


def test_native_recovery(fitted):
    np.testing.assert_array_equal(fitted.attachments, [0.0, 0.03])
    np.testing.assert_array_equal(fitted.detachments, [0.03, 1.0])
    np.testing.assert_allclose(fitted.correlations, TARGET, atol=1e-5, rtol=0)
    assert np.all(fitted.status == "solved")
    assert np.all(fitted.price_calls > 0)
    for index in np.ndindex(TARGET.shape):
        assert fitted.roots[index] == (fitted.correlations[index],)


def test_repricing(fitted, capsys):
    calls = fitted.price_calls.copy()
    for verbose in (False, True):
        errors = fitted.check_calibration(verbose)
        assert errors.shape == TARGET.shape
        np.testing.assert_allclose(errors, 0, atol=fitted.tol, rtol=0)
        assert capsys.readouterr().out.count("seller PV=") == (4 if verbose else 0)
    np.testing.assert_array_equal(fitted.price_calls, calls)


@pytest.mark.parametrize("k,days,expected", [
    (0.03, 0, 0.215), (1.0, 0, 0.315),
    (0.03, 146, 0.255), (1.0, 365, 0.415),
    (0.03, 730, 0.415), (1.0, 730, 0.515),
])
def test_time_interpolation(fitted, k, days, expected):
    rho = fitted.correlation_from_strike_dt(k, FIRST.add_days(days))
    assert rho == pytest.approx(expected, abs=1e-5)


@pytest.mark.parametrize("k", [0.0, 0.02, 0.05, 1.01, np.nan])
def test_unknown_tranche(fitted, k):
    with pytest.raises(FinError, match="Unknown tranche"):
        fitted.correlation_from_strike_dt(k, FIRST)


@pytest.mark.parametrize("dt", [FIRST.add_days(-1), LAST.add_days(1)])
def test_no_extrapolation(fitted, dt):
    with pytest.raises(FinError, match="outside"):
        fitted.correlation_from_strike_dt(0.03, dt)


def issuer(rate=0.4):
    return SimpleNamespace(recovery_rate=rate)


def analytic(price, **options):
    """Replace only the seller PV to isolate the actual search and policy code."""
    class Surface(CompoundCorrelationSurface):
        def _price(self, i, j, rho):
            return price(rho)

    return Surface(TODAY, [issuer()], [FIRST], [0.03], [[0.01]],
                   grid_size=10, max_corr=0.9, **options)


def pair(x):
    # Both roots lie between two samples with the same PV sign.
    return (x - 0.41) * (x - 0.43)


@pytest.mark.parametrize("policy,status,roots,expected", [
    ("lowest", "solved", (0.41,), 0.41),
    ("highest", "multiple", (0.41, 0.43), 0.43),
    ("unique", "multiple", (0.41, 0.43), None),
])
@pytest.mark.parametrize("sign", [-1, 1])
def test_multiple_roots(policy, status, roots, expected, sign):
    s = analytic(lambda x: sign * pair(x), root_policy=policy)
    assert s.status[0, 0] == status
    assert s.roots[0, 0] == pytest.approx(roots, abs=1e-7)
    if expected is None:
        assert np.isnan(s.correlations[0, 0])
        assert np.isnan(s.check_calibration()[0, 0])
        with pytest.raises(FinError, match="Unresolved"):
            s.correlation_from_strike_dt(0.03, FIRST)
    else:
        assert s.correlations[0, 0] == pytest.approx(expected, abs=1e-7)
        assert abs(s.check_calibration()[0, 0]) <= s.tol


@pytest.mark.parametrize("fn,expected", [
    (lambda x: x, 0.0), (lambda x: x - 0.9, 0.9),
    (lambda x: x - 0.4, 0.4), (lambda x: x - 0.337, 0.337),
    (lambda x: (x - 0.42)**2, 0.42),
])
def test_unique_root(fn, expected):
    s = analytic(fn, root_policy="unique", strict=True)
    assert s.status[0, 0] == "unique"
    assert s.roots[0, 0] == pytest.approx((expected,), abs=1e-7)
    assert s.correlations[0, 0] == pytest.approx(expected, abs=1e-7)
    np.testing.assert_array_equal(s.upfronts, [[0.0]])


@pytest.mark.parametrize("fn,status", [
    (lambda x: 0.0, "flat PV"), (lambda x: 1.0, "no root"),
    (lambda x: x - 0.95, "no root"), (pair, "multiple"),
])
def test_strict_and_permissive(fn, status):
    s = analytic(fn, root_policy="unique")
    assert s.status[0, 0] == status
    assert np.isnan(s.correlations[0, 0])
    assert np.isnan(s.check_calibration()[0, 0])
    with pytest.raises(FinError, match="Unresolved"):
        s.correlation_from_strike_dt(0.03, FIRST)
    with pytest.raises(FinError, match=status):
        analytic(fn, root_policy="unique", strict=True)


def test_lowest_stops_early():
    def price(x):
        return (x - 0.15) * (x - 0.75)

    low = analytic(price)
    high = analytic(price, root_policy="highest")
    assert low.correlations[0, 0] == pytest.approx(0.15)
    assert high.correlations[0, 0] == pytest.approx(0.75)
    assert low.price_calls[0, 0] < high.price_calls[0, 0]


def test_narrow_pair_near_zero():
    # Resolve both roots with a fine grid. A coarse scan may miss this pair.
    roots, status = _roots(lambda x: (x-.002)*(x-.005),
                           np.linspace(0, .999, 501), 1e-12)
    assert status == "multiple"
    assert roots == pytest.approx((.002, .005), abs=1e-8)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_pv(bad):
    with pytest.raises(FinError, match="Nonfinite seller PV"):
        analytic(lambda x: bad)


def test_unresolved_cell_is_isolated():
    class Mixed(CompoundCorrelationSurface):
        def _price(self, i, j, rho):
            return 1.0 if (i, j) == (1, 0) else rho - 0.2 - 0.1*i - 0.3*j

    s = Mixed(TODAY, [issuer()], [FIRST, LAST], [.03, .07], np.zeros((2, 2)))
    np.testing.assert_allclose(s.correlations, [[.2, .5], [np.nan, .6]], equal_nan=True)
    assert s.correlation_from_strike_dt(.07, FIRST.add_days(365)) == pytest.approx(.55)
    with pytest.raises(FinError, match="Unresolved"):
        s.correlation_from_strike_dt(.03, FIRST.add_days(365))


def build(**changes):
    args = dict(value_dt=TODAY, issuer_curves=[issuer()],
                maturity_dts=[FIRST, LAST], detachments=[.03, .07, 1.],
                running_cpns=np.full((2, 3), .01))
    args.update(changes)
    return CompoundCorrelationSurface(**args)


@pytest.mark.parametrize("changes,message", [
    (dict(issuer_curves=[]), "required"),
    (dict(maturity_dts=[]), "required"),
    (dict(step_in_dt=TODAY.add_days(-1)), "[Ss]tep-in"),
    (dict(step_in_dt=FIRST), "[Ss]tep-in"),
    (dict(maturity_dts=[TODAY]), "[Ss]tep-in"),
    (dict(maturity_dts=[FIRST, FIRST]), "increasing"),
    (dict(maturity_dts=[LAST, FIRST]), "increasing"),
    (dict(grid_size=2), "grid points"),
    (dict(grid_size=5.5), "grid points"),
    (dict(max_corr=0), "maximum correlation"),
    (dict(max_corr=1), "maximum correlation"),
    (dict(root_policy="nearest"), "policy"),
    (dict(detachments=[.60, 1.0]), "maximum portfolio loss"),
    (dict(num_points=7), "integration"),
    (dict(num_points=8.5), "integration"),
    (dict(tol=0), "tolerance"),
    (dict(tol=1), "tolerance"),
    (dict(tol=np.nan), "tolerance"),
    (dict(issuer_curves=[issuer(), issuer(.3)]), "[Rr]ecovery"),
    (dict(issuer_curves=[issuer(-.1)]), "[Rr]ecovery"),
    (dict(issuer_curves=[issuer(1)]), "[Rr]ecovery"),
    (dict(running_cpns=[.01]), "shape"),
    (dict(upfronts=[[0]]), "shape"),
    (dict(upfronts=np.full((2, 3), np.inf)), "finite"),
    (dict(running_cpns=np.full((2, 3), np.nan)), "finite"),
    (dict(running_cpns=np.full((2, 3), -.01)), "Negative"),
])
def test_invalid_inputs(changes, message):
    with pytest.raises(FinError, match=message):
        build(**changes)


@pytest.mark.parametrize("grid", [
    [], [[.03]], [0], [-.1], [.03, .03], [.07, .03], [.03, .030000001],
    [1.01], [np.nan], [np.inf],
])
def test_invalid_detachments(grid):
    with pytest.raises(FinError, match="detachment"):
        build(detachments=grid)
