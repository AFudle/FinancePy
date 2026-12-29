"""Bootstrap Gaussian base correlations from contiguous CDS index tranches."""

import numpy as np
from scipy.optimize import brentq

from ...products.credit.cds_tranche import CDSTranche, DefaultLossDbnAlgoTypes
from ...utils.date import Date
from ...utils.error import FinError
from ...utils.helpers import label_to_string
from ..curves.cds_curve import CDSCurve


########################################################################################
# Calibrate Base Correlaytion curve to a set of contiguous market tranches
########################################################################################


def _solve_to_horizon(tranches, price, tol):
    """Hold the previous correlation fixed and fit one new node at a time."""

    nodes = []
    lower = 0.0

    for j, tranche in enumerate(tranches):

        if tranche.k2 == 1.0:
            break

        def objective(rho):
            return price(j, lower, rho)

        name = f"{tranche.maturity_dt} [{tranche.k1:.2%}, {tranche.k2:.2%}]"

        # Avoid the singular unit loading in the Gaussian conditional probabilities.
        upper = 0.999

        left, right = objective(0.0), objective(upper)

        if not np.isfinite([left, right]).all() or abs(right - left) <= tol:
            raise FinError(f"{name}: base correlation is not identifiable")

        # Using bisection locate the base correlation root
        if abs(left) <= tol:
            rho = 0.0
        elif abs(right) <= tol:
            rho = upper
        elif left * right > 0:
            raise FinError(f"{name}: no bracket. Seller PVs {left:.9g}, {right:.9g}")
        else:
            try:
                rho = brentq(objective, 0.0, upper, xtol=1e-12)
            except (ValueError, RuntimeError) as exc:
                raise FinError(f"{name}: root search failed") from exc

        if not abs(objective(rho)) <= tol:
            raise FinError(f"{name}: repricing error exceeds tolerance")

        nodes.append(rho)
        lower = rho

    return nodes


########################################################################################


class BaseCorrelationSurface:
    """Fit a common grid of base correlations independently at each maturity.

    Supply index-adjusted issuer curves and ascending detachment points.
    Attachment starts at zero. Rows of running_cpns and upfronts are maturities,
    columns are tranches. Quotes are decimals per unit tranche notional with
    positive upfront received by the seller. A final 1.0 is a check only.
    """

    def __init__(
        self,
        value_dt: Date,
        issuer_curves: list[CDSCurve],
        maturity_dts: list[Date],
        detachments,
        running_cpns,
        upfronts=None,
        step_in_dt: Date | None = None,
        num_points: int = 64,
        tol: float = 1e-8,
    ):
        self.value_dt = value_dt
        self.step_in_dt = value_dt if step_in_dt is None else step_in_dt
        self.issuer_curves = list(issuer_curves)
        self.maturity_dts = list(maturity_dts)
        self.detachments = np.array(detachments, dtype=float)
        self.running_cpns = np.array(running_cpns, dtype=float)
        self.upfronts = (np.zeros_like(self.running_cpns) if upfronts is None
                         else np.array(upfronts, dtype=float))
        self.num_points = num_points
        self.tol = tol

        if not self.issuer_curves or not self.maturity_dts:
            raise FinError("Issuer curves and maturities are required")

        if self.step_in_dt < value_dt or self.maturity_dts[0] <= self.step_in_dt:
            raise FinError("Require value date <= step-in date < first maturity")

        self._days = np.array([dt - value_dt for dt in self.maturity_dts])

        if np.any(np.diff(self._days) <= 0):
            raise FinError("Maturities must be strictly increasing")

        if not isinstance(num_points, int) or num_points < 8 or not 0 < tol < 1:
            raise FinError("Invalid integration point count or PV tolerance")

        recovery = self.issuer_curves[0].recovery_rate

        if not 0 <= recovery < 1 or any(c.recovery_rate != recovery for c in self.issuer_curves):
            raise FinError("Require a common fixed recovery in [0, 1)")

        k = self.detachments

        if (k.ndim != 1 or not k.size or not np.isfinite(k).all()
                or k[-1] > 1 or np.any(np.diff(np.r_[0.0, k]) < 1e-8)):
            raise FinError("Require increasing detachments in (0, 1]")

        self.strikes = k[k < 1.0]

        if not self.strikes.size or self.strikes[-1] >= 1 - recovery:
            raise FinError("Calibrated strikes must lie strictly below maximum portfolio loss")

        shape = (len(self.maturity_dts), len(k))

        for quotes in (self.running_cpns, self.upfronts):
            if quotes.shape != shape or not np.isfinite(quotes).all():
                raise FinError(f"Expected finite quote matrices of shape {shape}")

        if np.any(self.running_cpns < 0):
            raise FinError("Negative running coupon")

        self._build_surface()

    ####################################################################################

    def _price(self, i, j, lower, upper):
        """Seller PV per unit of tranche notional using FinancePy cash flows."""
        return self._tranches[i][j].value_bc(
            self.value_dt, self.issuer_curves, float(self.upfronts[i, j]),
            float(self.running_cpns[i, j]), lower, upper, self.num_points,
            DefaultLossDbnAlgoTypes.RECURSION,
        )[0]

    ####################################################################################

    def _build_surface(self):
        self._tranches = []
        self.correlations = np.empty((len(self.maturity_dts), len(self.strikes)))
        for i, dt in enumerate(self.maturity_dts):
            row = [
                CDSTranche(self.step_in_dt, dt, float(a), float(d),
                           notional=1.0, long_protect=False)
                for a, d in zip(np.r_[0.0, self.detachments[:-1]], self.detachments)
            ]
            self._tranches.append(row)
            self.correlations[i] = _solve_to_horizon(
                row, lambda j, lo, hi: self._price(i, j, lo, hi), self.tol
            )

    ####################################################################################

    def correlation_from_strike_dt(self, k: float, maturity_dt: Date) -> float:
        """Linear interpolation in detachment and calendar days, no extrapolation."""
        days = maturity_dt - self.value_dt
        if not (self.strikes[0] <= k <= self.strikes[-1]
                and self._days[0] <= days <= self._days[-1]):
            raise FinError("Outside the calibrated correlation surface")
        values = [np.interp(k, self.strikes, row) for row in self.correlations]
        return float(np.interp(days, self._days, values))

    ####################################################################################

    def check_calibration(self, verbose: bool = False) -> np.ndarray:
        """Reprice all quotes. The optional last column is the super-senior residual."""
        errors = np.empty_like(self.upfronts)
        for i, dt in enumerate(self.maturity_dts):
            lower = 0.0
            for j, k in enumerate(self.detachments):
                # At 100% the upper base loss is independent of correlation.
                upper = 0.0 if k == 1 else self.correlations[i, j]
                errors[i, j] = self._price(i, j, lower, upper)
                if verbose:
                    label = "check" if k == 1 else f"{upper:.6%}"
                    print(f"{dt}  K={k:.3%}  rho={label}  seller PV={errors[i, j]:+.9g}")
                lower = upper
        return errors

    ####################################################################################

    def plot_correlation_curves(self):
        """Plot one base correlation curve per maturity."""
        import matplotlib.pyplot as plt

        for dt, row in zip(self.maturity_dts, self.correlations):
            plt.plot(100 * self.strikes, 100 * row, "o-", label=str(dt))
        plt.xlabel(r"Detachment (\%)")
        plt.ylabel(r"Base correlation (\%)")
        plt.legend()

    ####################################################################################

    def __repr__(self) -> str:
        s = label_to_string("OBJECT TYPE", type(self).__name__)
        s += label_to_string("VALUE DATE", self.value_dt)
        s += label_to_string("DETACHMENTS", self.strikes)
        for dt, row in zip(self.maturity_dts, self.correlations):
            s += label_to_string(str(dt), row)
        return s

    def _print(self):
        print(self)
