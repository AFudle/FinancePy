"""Independent Gaussian compound correlations for contiguous CDS index tranches."""

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from ...products.credit.cds_tranche import CDSTranche, DefaultLossDbnAlgoTypes
from ...utils.date import Date
from ...utils.error import FinError
from ...utils.helpers import label_to_string
from ..curves.cds_curve import CDSCurve


########################################################################################


def _roots(price, grid, tol, lowest_only=False):
    """Find compound correlations in ascending order of correlation.

    A mezzanine tranche can have two roots with the same PV sign at both
    ends of the search interval. Check for a local turning point as well
    as changes in sign. A finite grid can still miss a narrow pair of roots.
    """

    cache = {}
    roots = []

    def seller_pv(rho):
        """Reuse the prices at the ends of each Brent bracket."""

        rho = float(rho)

        if rho in cache:
            return cache[rho]

        pv = float(price(rho))

        if not np.isfinite(pv):
            raise FinError(f"Nonfinite seller PV at correlation {rho}")

        cache[rho] = pv
        return pv

    def objective(rho):
        # Within a bracket the stopping criterion is the quoted PV tolerance.
        pv = seller_pv(rho)

        if abs(pv) <= tol:
            return 0.0

        return pv

    def add_root(rho):
        if abs(seller_pv(rho)) > tol:
            raise FinError(f"Repricing failed at correlation {rho}")

        if len(roots) == 0 or abs(rho - roots[-1]) > 1.0e-8:
            roots.append(float(rho))

    def find_turn(rho1, rho2, sign):

        def signed_pv(rho):
            return sign * seller_pv(rho)

        result = minimize_scalar(
            signed_pv,
            bounds=(rho1, rho2),
            method="bounded",
            options={"xatol": 1.0e-13},
        )

        if not result.success:
            raise FinError("Unable to locate turning point in tranche PV")

        return result.x

    # Keep three consecutive samples. Only refine turns towards zero.
    x0 = grid[0]
    x1 = x0
    y0 = seller_pv(x0)
    y1 = y0
    first_pv = y0
    min_pv = y0
    max_pv = y0

    for i in range(1, len(grid)):

        x2 = grid[i]
        y2 = seller_pv(x2)

        min_pv = min(min_pv, y2)
        max_pv = max(max_pv, y2)

        if max_pv - min_pv > tol and abs(first_pv) <= tol and not roots:
            add_root(grid[0])

            if lowest_only:
                return tuple(roots), "solved"

        if y1 * y2 < 0.0 and max_pv - min_pv > tol:

            rho = brentq(objective, x1, x2, xtol=1.0e-13)
            add_root(rho)

        elif y2 == 0.0 and max_pv - min_pv > tol:

            add_root(x2)

        elif i >= 2 and y0 * y1 > 0.0 and y1 * y2 > 0.0:

            minimum = y1 > 0.0 and y0 > y1 and y2 >= y1
            maximum = y1 < 0.0 and y0 < y1 and y2 <= y1

            if minimum or maximum:

                sign = 1.0
                if maximum:
                    sign = -1.0

                turn = find_turn(x0, x2, sign)
                pv = seller_pv(turn)

                if y0 * pv < 0.0:
                    # Refine close pairs with the actual PV to keep them distinct.
                    rho = brentq(seller_pv, x0, turn, xtol=1.0e-13)
                    add_root(rho)

                    if not lowest_only:
                        rho = brentq(seller_pv, turn, x2, xtol=1.0e-13)
                        add_root(rho)

                elif abs(pv) <= tol and max_pv - min_pv > tol:
                    add_root(turn)

        if lowest_only and len(roots) > 0 and max_pv - min_pv > tol:
            return tuple(roots), "solved"

        x0 = x1
        y0 = y1
        x1 = x2
        y1 = y2

    if max_pv - min_pv <= tol:
        if min_pv <= tol and max_pv >= -tol:
            return (), "flat PV"
        return (), "no root"

    if abs(first_pv) <= tol and len(roots) == 0:
        add_root(grid[0])

    if abs(y1) <= tol and abs(y0) > tol and y0 * y1 >= 0.0:
        add_root(x1)

    if len(roots) == 0:
        return (), "no root"

    if lowest_only:
        return (roots[0],), "solved"

    if len(roots) == 1:
        return tuple(roots), "unique"

    return tuple(roots), "multiple"


########################################################################################


class CompoundCorrelationSurface:
    """Calibrate each tranche independently using one correlation at both ends.

    Rows of the quote matrices represent maturities. Columns are contiguous
    tranches starting at zero. Coupons and upfronts are decimals per unit
    tranche notional. Positive upfronts are received by the protection seller.

    The default search stops at the lowest detected root. The 'unique' and
    'highest' policies scan the full grid. Unresolved quotes return NaN unless
    strict is True. A detachment of 100% is included in the calibration.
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
        tol: float = 1.0e-8,
        *,
        grid_size: int = 51,
        max_corr: float = 0.999,
        root_policy: str = "lowest",
        strict: bool = False,
        algorithm: DefaultLossDbnAlgoTypes = DefaultLossDbnAlgoTypes.RECURSION,
    ):

        if step_in_dt is None:
            step_in_dt = value_dt

        self.value_dt = value_dt
        self.step_in_dt = step_in_dt
        self.issuer_curves = list(issuer_curves)
        self.maturity_dts = list(maturity_dts)
        self.detachments = np.array(detachments, dtype=float)
        self.running_cpns = np.array(running_cpns, dtype=float)

        if upfronts is None:
            self.upfronts = np.zeros_like(self.running_cpns)
        else:
            self.upfronts = np.array(upfronts, dtype=float)

        self.num_points = num_points
        self.tol = tol
        self.algorithm = algorithm
        self.root_policy = root_policy
        self.strict = strict

        if not isinstance(num_points, int) or num_points < 8:
            raise FinError("Require at least eight integration points")

        if not isinstance(grid_size, int) or grid_size < 3:
            raise FinError("Require at least three correlation grid points")

        if not 0.0 < max_corr < 1.0 or not 0.0 < tol < 1.0:
            raise FinError("Invalid maximum correlation or PV tolerance")

        if root_policy not in ("lowest", "unique", "highest"):
            raise FinError("Unknown root selection policy")

        self.grid = np.linspace(0.0, max_corr, grid_size)
        self._check_inputs()
        self._build_surface()

    ####################################################################################

    def _check_inputs(self):

        if len(self.issuer_curves) == 0 or len(self.maturity_dts) == 0:
            raise FinError("Issuer curves and maturities are required")

        if self.step_in_dt < self.value_dt:
            raise FinError("Step-in date precedes value date")

        num_dates = len(self.maturity_dts)
        self._days = np.empty(num_dates)
        previous_dt = self.step_in_dt

        for i in range(num_dates):
            dt = self.maturity_dts[i]

            if dt <= previous_dt:
                raise FinError("Require increasing maturities after step-in")

            self._days[i] = dt - self.value_dt
            previous_dt = dt

        recovery = self.issuer_curves[0].recovery_rate

        if not 0.0 <= recovery < 1.0:
            raise FinError("Recovery must lie in [0, 1)")

        for curve in self.issuer_curves:
            if curve.recovery_rate != recovery:
                raise FinError("Require a common fixed recovery")

        if self.detachments.ndim != 1 or self.detachments.size == 0:
            raise FinError("Supply a vector of detachment points")

        num_tranches = len(self.detachments)
        self.attachments = np.zeros(num_tranches)
        k1 = 0.0

        for j in range(num_tranches):
            k2 = self.detachments[j]

            if not np.isfinite(k2) or k2 > 1.0 or k2 - k1 < 1.0e-8:
                raise FinError("Require increasing detachments in (0, 1]")

            if k1 >= 1.0 - recovery:
                raise FinError("Attachment reaches maximum portfolio loss")

            self.attachments[j] = k1
            k1 = k2

        shape = (num_dates, num_tranches)

        for quotes in (self.running_cpns, self.upfronts):
            if quotes.shape != shape or not np.isfinite(quotes).all():
                raise FinError(f"Require finite quote matrices of shape {shape}")

        if np.any(self.running_cpns < 0.0):
            raise FinError("Negative running coupon")

    ####################################################################################

    def _price(self, i, j, rho):
        """Calculate the seller PV per unit tranche notional."""

        # A compound correlation applies to both attachment and detachment.
        values = self._tranches[i][j].value_bc(
            self.value_dt,
            self.issuer_curves,
            float(self.upfronts[i, j]),
            float(self.running_cpns[i, j]),
            rho,
            rho,
            self.num_points,
            self.algorithm,
        )

        return values[0]

    ####################################################################################

    def _calibrate_tranche(self, i, j):

        def price(rho):
            self.price_calls[i, j] += 1
            return self._price(i, j, rho)

        lowest_only = self.root_policy == "lowest"
        roots, status = _roots(price, self.grid, self.tol, lowest_only)

        self.roots[i, j] = roots
        self.status[i, j] = status

        if len(roots) == 1:
            self.correlations[i, j] = roots[0]
        elif len(roots) > 1 and self.root_policy == "highest":
            self.correlations[i, j] = roots[-1]
        elif self.strict:
            raise FinError(f"Unresolved compound correlation ({status})")

    ####################################################################################

    def _build_surface(self):

        num_dates = len(self.maturity_dts)
        num_tranches = len(self.detachments)
        shape = (num_dates, num_tranches)

        self._tranches = []
        self.correlations = np.full(shape, np.nan)
        self.roots = np.empty(shape, dtype=object)
        self.status = np.empty(shape, dtype=object)
        self.price_calls = np.zeros(shape, dtype=int)

        for i in range(num_dates):

            dt = self.maturity_dts[i]
            row = []
            self._tranches.append(row)

            for j in range(num_tranches):

                k1 = float(self.attachments[j])
                k2 = float(self.detachments[j])

                tranche = CDSTranche(
                    self.step_in_dt,
                    dt,
                    k1,
                    k2,
                    notional=1.0,
                    long_protect=False,
                )

                row.append(tranche)

                try:
                    self._calibrate_tranche(i, j)
                except (FinError, ValueError, RuntimeError) as exc:
                    name = f"{dt} [{k1:.2%}, {k2:.2%}]"
                    raise FinError(f"{name} {exc}") from exc

    ####################################################################################

    def check_calibration(self, verbose: bool = False) -> np.ndarray:
        """Reprice independently of the calibration cache."""

        errors = np.full_like(self.correlations, np.nan)

        for i in range(len(self.maturity_dts)):
            for j in range(len(self.detachments)):

                rho = self.correlations[i, j]

                if np.isfinite(rho):
                    errors[i, j] = self._price(i, j, float(rho))

                if verbose:
                    dt = self.maturity_dts[i]
                    k1 = self.attachments[j]
                    k2 = self.detachments[j]
                    print(
                        f"{dt} [{k1:.2%}, {k2:.2%}] "
                        f"rho={rho:.6%} seller PV={errors[i, j]:+.9g}"
                    )

        return errors

    ####################################################################################

    def correlation_from_strike_dt(self, k: float, maturity_dt: Date) -> float:
        """Interpolate in time for an existing tranche."""

        days = maturity_dt - self.value_dt

        if days < self._days[0] or days > self._days[-1]:
            raise FinError("Maturity outside calibrated surface")

        for j in range(len(self.detachments)):
            if abs(self.detachments[j] - k) <= 1.0e-12:
                rho = np.interp(days, self._days, self.correlations[:, j])

                if not np.isfinite(rho):
                    raise FinError("Unresolved compound correlation")

                return float(rho)

        raise FinError("Unknown tranche detachment")

    ####################################################################################

    def plot_correlation_curves(self):
        """Plot the selected compound correlation at each maturity."""

        import matplotlib.pyplot as plt

        labels = []

        for j in range(len(self.detachments)):
            k1 = self.attachments[j]
            k2 = self.detachments[j]
            labels.append(f"{k1:.2%}-{k2:.2%}")

        for i in range(len(self.maturity_dts)):
            dt = self.maturity_dts[i]
            plt.plot(labels, 100.0 * self.correlations[i], "o-", label=str(dt))

        plt.xlabel("Tranche")
        plt.ylabel("Compound correlation (%)")
        plt.legend()

    ####################################################################################

    def __repr__(self) -> str:

        s = label_to_string("OBJECT TYPE", type(self).__name__)
        s += label_to_string("VALUE DATE", self.value_dt)
        s += label_to_string("DETACHMENTS", self.detachments)

        for i in range(len(self.maturity_dts)):
            dt = self.maturity_dts[i]
            s += label_to_string(str(dt), self.correlations[i])

        return s

    ####################################################################################

    def _print(self):
        print(self)

