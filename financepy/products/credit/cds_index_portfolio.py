##############################################################################
# Copyright (C) 2018, 2019, 2020 Dominic O'Kane
##############################################################################


from math import isfinite

import numpy as np
from scipy.optimize import brentq

from ...utils.date import Date
from ...utils.global_types import CDSModelTypes
from ...utils.helpers import times_from_dates
from ...models.cds_okane_turnbull_model import prot_leg_pv_ot_numba, rpv01_ot_numba
from ...models.cds_isda_model import prot_leg_pv_isda_numba, rpv01_isda_numba
from ...utils.calendar import CalendarTypes
from ...utils.calendar import BusDayAdjustTypes, DateGenRuleTypes
from ...utils.day_count import DayCountTypes
from ...utils.frequency import FrequencyTypes
from ...utils.error import FinError
from ...products.credit.cds import CDS
from ...market.curves.discount_curve import DiscountCurve
from ...market.curves.cds_curve import CDSCurve
from ...utils.helpers import check_argument_types
from ...utils.helpers import label_to_string
from ...utils.check_values import check_curve_dt
from ...utils.global_vars import CLEAN, G_DAYS_IN_YEAR

###########################################################################
# TODO: Move index spd details into class and then pass in issuer discount
#       to the function when doing the adjustment
###########################################################################


class CDSIndexPortfolio:
    """This class manages the calculations associated with an equally weighted
    portfolio of CDS contracts with the same maturity date."""

    def __init__(
        self,
        freq_type: FrequencyTypes = FrequencyTypes.QUARTERLY,
        accrual_dc_type: DayCountTypes = DayCountTypes.ACT_360,
        calendar_type: CalendarTypes = CalendarTypes.WEEKEND,
        bus_day_adjust_type: BusDayAdjustTypes = BusDayAdjustTypes.FOLLOWING,
        date_gen_rule_type: DateGenRuleTypes = DateGenRuleTypes.BACKWARD,
    ) -> None:
        """Create Fincds_index_portfolio object. Note that all of the inputs
        have a default value which reflects the CDS market standard."""

        check_argument_types(self.__init__, locals())

        self.accrual_dc_type = accrual_dc_type
        self.date_gen_rule_type = date_gen_rule_type
        self.calendar_type = calendar_type
        self.freq_type = freq_type
        self.bus_day_adjust_type = bus_day_adjust_type

    ####################################################################################

    def _cds(self, step_in_dt: Date, maturity_dt: Date):
        """Create a CDS with the conventions of this portfolio."""
        return CDS(
            step_in_dt,
            maturity_dt,
            0.0,
            1.0,
            True,
            self.freq_type,
            self.accrual_dc_type,
            self.calendar_type,
            self.bus_day_adjust_type,
            self.date_gen_rule_type,
        )

    ####################################################################################

    def intrinsic_rpv01(self, value_dt: Date, step_in_dt: Date, maturity_dt: Date, issuer_curves: list[DiscountCurve]):
        """Calculation of the risky PV01 of the CDS portfolio by taking the
        average of the risky PV01s of each contract."""

        num_credits = len(issuer_curves)

        cds_contract = self._cds(step_in_dt, maturity_dt)

        intrinsic_rpv01 = 0.0

        for m in range(0, num_credits):

            ret_value = cds_contract.rpv01(value_dt, issuer_curves[m])

            clean_rpv01 = ret_value[CLEAN]

            intrinsic_rpv01 += clean_rpv01

        intrinsic_rpv01 /= num_credits
        return intrinsic_rpv01

    ####################################################################################

    def intrinsic_prot_leg_pv(self, value_dt: Date, step_in_dt: Date, maturity_dt: Date, issuer_curves: list[DiscountCurve]):
        """Calculation of intrinsic protection leg value of the CDS portfolio
        by taking the average sum the protection legs of each contract."""

        num_credits = len(issuer_curves)

        intrinsic_prot_pv = 0.0

        # All contracts have same flows so only need one object
        cds_contract = self._cds(step_in_dt, maturity_dt)

        for m in range(0, num_credits):
            prot_pv = cds_contract.prot_leg_pv(value_dt, issuer_curves[m], issuer_curves[m].recovery_rate)

            intrinsic_prot_pv += prot_pv

        intrinsic_prot_pv /= num_credits
        return intrinsic_prot_pv

    ####################################################################################

    def intrinsic_spread(self, value_dt: Date, step_in_dt: Date, maturity_dt: Date, issuer_curves: list[DiscountCurve]):
        """Calculation of the intrinsic spd of the CDS portfolio as the one
        which would make the value of the protection legs equal to the value of
        the premium legs if all premium legs paid the same spd."""

        check_curve_dt(value_dt, *issuer_curves)

        intrinsic_prot_pv = self.intrinsic_prot_leg_pv(value_dt, step_in_dt, maturity_dt, issuer_curves)

        intrinsic_rpv01 = self.intrinsic_rpv01(value_dt, step_in_dt, maturity_dt, issuer_curves)

        intrinsic_spd = intrinsic_prot_pv / intrinsic_rpv01

        return intrinsic_spd

    ####################################################################################

    def average_spread(self, value_dt: Date, step_in_dt: Date, maturity_dt: Date, issuer_curves: list[DiscountCurve]):
        """Calculates the average par CDS spd of the CDS portfolio."""

        check_curve_dt(value_dt, *issuer_curves)

        num_credits = len(issuer_curves)

        cds_contract = self._cds(step_in_dt, maturity_dt)

        average_spd = 0.0

        for m in range(0, num_credits):
            spd = cds_contract.par_spread(value_dt, issuer_curves[m], issuer_curves[m].recovery_rate)
            average_spd += spd

        average_spd /= num_credits
        return average_spd

    ####################################################################################

    def total_spread(self, value_dt: Date, step_in_dt: Date, maturity_dt: Date, issuer_curves: list[DiscountCurve]):
        """Calculates the total CDS spd of the CDS portfolio by summing
        over all of the issuers and adding the spd with no weights."""

        check_curve_dt(value_dt, *issuer_curves)

        num_credits = len(issuer_curves)

        cds_contract = self._cds(step_in_dt, maturity_dt)

        total_spd = 0.0

        for m in range(0, num_credits):
            spd = cds_contract.par_spread(value_dt, issuer_curves[m], issuer_curves[m].recovery_rate)
            total_spd += spd

        return total_spd

    ####################################################################################

    def min_spread(self, value_dt: Date, step_in_dt: Date, maturity_dt: Date, issuer_curves: list[DiscountCurve]):
        """Calculates the minimum par CDS spd across all of the issuers in
        the CDS portfolio."""

        check_curve_dt(value_dt, *issuer_curves)

        num_credits = len(issuer_curves)

        if num_credits < 1:
            raise FinError("Number of credits in index must be > 1 and not" + str(num_credits))

        cds_contract = self._cds(step_in_dt, maturity_dt)

        min_spd = cds_contract.par_spread(value_dt, issuer_curves[0], issuer_curves[0].recovery_rate)

        for m in range(1, num_credits):
            spd = cds_contract.par_spread(value_dt, issuer_curves[m], issuer_curves[m].recovery_rate)
            if spd < min_spd:
                min_spd = spd

        return min_spd

    ####################################################################################

    def max_spread(self, value_dt: Date, step_in_dt: Date, maturity_dt: Date, issuer_curves: list[DiscountCurve]):
        """Calculates the maximum par CDS spd across all of the issuers in
        the CDS portfolio."""

        check_curve_dt(value_dt, *issuer_curves)

        num_credits = len(issuer_curves)

        if num_credits < 1:
            raise FinError("Number of credits in index must be > 1 and not " + str(num_credits))

        cds_contract = self._cds(step_in_dt, maturity_dt)

        max_spd = cds_contract.par_spread(value_dt, issuer_curves[0], issuer_curves[0].recovery_rate)

        for m in range(1, num_credits):
            spd = cds_contract.par_spread(value_dt, issuer_curves[m], issuer_curves[m].recovery_rate)
            if spd > max_spd:
                max_spd = spd

        return max_spd

    ####################################################################################

    def spread_adjust_intrinsic(
        self,
        value_dt: Date,
        issuer_curves: list[DiscountCurve],
        index_cpns: float,
        index_upfronts,
        index_maturity_dts,
        index_recovery_rate: float,
        tolerance=1e-7,
    ):
        """Scale constituent CDS coupons to reproduce the index quotations.

        Fit one multiplier per maturity. Use a shorter bootstrap during the
        search when all relevant cash flows are covered by the shorter curve.
        Return full issuer curves with independent sets of CDS contracts.
        """

        num_credits = len(issuer_curves)
        num_index_dates = len(index_cpns)

        if num_credits == 0:
            raise FinError("At least one issuer curve is required")

        check_curve_dt(value_dt, *issuer_curves)

        if len(index_upfronts) != num_index_dates:
            raise FinError("Require one upfront for each index coupon")

        if len(index_maturity_dts) != num_index_dates:
            raise FinError("Require one maturity for each index coupon")

        if not 0.0 < tolerance < 1.0:
            raise FinError("Invalid spread adjustment tolerance")

        libor_curve = issuer_curves[0].libor_curve
        contracts = issuer_curves[0].cds_contracts
        num_dates = len(contracts)

        if num_index_dates > num_dates:
            raise FinError("More index maturities than issuer CDS maturities")

        # The original spread adjustment associates index quote j with
        # constituent coupon j. Check that all issuers use the same dates.

        for issuer in issuer_curves:

            if len(issuer.cds_contracts) != num_dates:
                raise FinError("Issuer CDS curve lengths differ")

            for j in range(num_dates):
                if issuer.cds_contracts[j].maturity_dt != contracts[j].maturity_dt:
                    raise FinError("Issuer CDS maturities differ")

        # Create the contracts once. Only the current coupon changes during
        # iteration. Do not change any of the input curves or their contracts.

        trial_contracts = []
        multipliers = [1.0] * num_dates

        for j in range(num_dates):
            dt = contracts[j].maturity_dt
            trial_contracts.append(CDS(value_dt, dt, 1.0))

        for i_mat in range(num_index_dates):

            maturity_dt = index_maturity_dts[i_mat]
            index_cds = self._cds(value_dt, maturity_dt)
            coupon = index_cpns[i_mat]
            upfront = index_upfronts[i_mat]

            # Include the next node if a payment rolls beyond maturity.
            # The standard CDSCurve bootstrap uses local interpolation.
            # Keep the full curve for unmatched grids or unavailable schedules.

            count = num_dates

            payment_dts = getattr(index_cds, "payment_dts", ())

            if maturity_dt == contracts[i_mat].maturity_dt and len(payment_dts) > 0:

                count = i_mat + 1
                last_dt = max(maturity_dt, payment_dts[-1])

                while count < num_dates and contracts[count - 1].maturity_dt < last_dt:
                    count += 1

            active_contracts = trial_contracts[:count]
            multiplier = 1.0
            previous_multiplier = 1.0
            previous_error = 0.0

            for iteration in range(100):

                sum_prot = 0.0
                sum_rpv01 = 0.0

                for issuer in issuer_curves:

                    for j in range(count):
                        spread = issuer.cds_contracts[j].running_cpn
                        active_contracts[j].running_cpn = spread * multipliers[j]

                    curve = CDSCurve(
                        value_dt,
                        active_contracts,
                        libor_curve,
                        issuer.recovery_rate,
                    )

                    sum_prot += index_cds.prot_leg_pv(
                        value_dt, curve, index_recovery_rate
                    )
                    sum_rpv01 += index_cds.rpv01(value_dt, curve)[CLEAN]

                avg_prot = sum_prot / num_credits
                avg_rpv01 = sum_rpv01 / num_credits
                target = upfront + coupon * avg_rpv01
                error = target - avg_prot

                if not isfinite(error) or avg_prot < 0.0:
                    raise FinError(f"Invalid index PV at {maturity_dt}")

                if error == 0.0:
                    break

                # Retain the original relative convergence test. Store the
                # multiplier that was actually priced when the test passes.

                ratio = target / (avg_prot + 1.0e-14)

                if abs(ratio - 1.0) <= tolerance:
                    break

                # Start with the original proportional update. From the
                # second trial use the slope of the last two index PVs.
                # Limit extrapolation when the slope is nearly flat.

                step = multiplier * (ratio - 1.0)
                next_multiplier = multiplier + step

                if iteration > 0 and error != previous_error:

                    change = multiplier - previous_multiplier
                    slope_step = -error * change / (error - previous_error)

                    if slope_step * step > 0.0 and abs(slope_step) <= 2.0 * abs(step):
                        if multiplier + slope_step > 0.0:
                            next_multiplier = multiplier + slope_step

                if next_multiplier <= 0.0 or not isfinite(next_multiplier):
                    raise FinError(f"Invalid spread multiplier at {maturity_dt}")

                previous_multiplier = multiplier
                previous_error = error
                multiplier = next_multiplier
                multipliers[i_mat] = multiplier

            else:
                raise FinError(f"Spread adjustment failed at {maturity_dt}")

        # Build complete curves, including the unquoted maturities.
        adjusted_issuer_curves = []

        for issuer in issuer_curves:

            recovery_rate = issuer.recovery_rate
            adjusted_cds_contracts = []

            for j in range(0, num_dates):

                orig_spd = issuer.cds_contracts[j].running_cpn
                new_spd = orig_spd * multipliers[j]

                adjusted_cds_contracts.append(CDS(value_dt, contracts[j].maturity_dt, new_spd))

            adjusted_curve = CDSCurve(
                value_dt,
                adjusted_cds_contracts,
                libor_curve,
                recovery_rate,
            )

            adjusted_issuer_curves.append(adjusted_curve)

        return adjusted_issuer_curves

    ####################################################################################

    def hazard_rate_adjust_intrinsic(
        self,
        value_dt: Date,
        issuer_curves: list[DiscountCurve],
        index_cpns: float,
        index_up_fronts,
        index_maturity_dts,
        index_recovery_rate: float,
        tolerance=1e-7,
        max_iterations=500,
    ):
        """Fit one nonnegative forward hazard multiplier per index interval.

        Insert missing index dates using flat forward hazards. A multiplier
        scales every issuer's original integrated hazard over the interval.
        Later forward hazards are preserved. The returned curves contain
        survival probabilities, without recalibrated single-name contracts.
        """

        num_credits = len(issuer_curves)
        num_dates = len(index_maturity_dts)

        if num_credits == 0 or num_dates == 0:
            raise FinError("Issuer curves and index maturities are required")

        if len(index_cpns) != num_dates or len(index_up_fronts) != num_dates:
            raise FinError("Require one coupon and upfront per maturity")

        if not 0.0 < tolerance < 1.0 or max_iterations < 1:
            raise FinError("Invalid calibration tolerance or iteration limit")

        if not 0.0 <= index_recovery_rate < 1.0:
            raise FinError("Invalid index recovery rate")

        check_curve_dt(value_dt, *issuer_curves)

        # Locate the index dates. Additional issuer nodes between index dates
        # are permitted. Store the original probabilities for every trial.

        index_contracts = []
        node_numbers = []
        original_qs = []
        adjusted_curves = []
        previous_dt = value_dt

        for j in range(num_dates):
            dt = index_maturity_dts[j]

            if dt <= previous_dt:
                raise FinError("Require increasing future index maturities")

            if not isfinite(index_cpns[j]) or not isfinite(index_up_fronts[j]):
                raise FinError("Nonfinite index quote")

            index_contracts.append(self._cds(value_dt, dt))
            previous_dt = dt

        for issuer in issuer_curves:

            times = np.array(issuer._times, dtype=float)
            qs = np.array(issuer._qs, dtype=float)

            if len(times) != len(qs) or len(qs) < 2:
                raise FinError("Invalid issuer curve dimensions")

            if times[0] != 0.0 or qs[0] != 1.0:
                raise FinError("Require unit survival at time zero")

            for k in range(1, len(times)):
                if not isfinite(times[k]) or times[k] <= times[k - 1]:
                    raise FinError("Invalid issuer times")
                if not 0.0 < qs[k] <= qs[k - 1]:
                    raise FinError("Require positive nonincreasing survival")

            nodes = [0]
            k = 1

            for dt in index_maturity_dts:
                t = times_from_dates(value_dt, dt, issuer.dc_type)

                while k < len(times) and times[k] < t - 1.0e-10:
                    k += 1

                # Split the original interval without changing its hazard.
                # Beyond the last node continue the last forward hazard.
                if k == len(times) or abs(times[k] - t) > 1.0e-10:

                    right = min(k, len(times) - 1)
                    left = right - 1
                    weight = (t - times[left]) / (times[right] - times[left])
                    conditional_q = qs[right] / qs[left]
                    q = qs[left] * pow(conditional_q, weight)

                    if q <= 0.0:
                        raise FinError(f"Survival underflow at {dt}")

                    times = np.insert(times, k, t)
                    qs = np.insert(qs, k, q)

                nodes.append(k)
                k += 1

            # intrinsic_spread uses the recovery stored on the returned curve.
            # Match the recovery used to fit the index protection leg.
            curve = CDSCurve(
                value_dt, [], issuer.libor_curve, index_recovery_rate,
                dc_type=issuer.dc_type,
                interp_method=issuer.interp_method,
                cds_model=issuer.cds_model,
            )
            curve.set_times(times)
            curve.set_qs(qs.copy())

            original_qs.append(qs)
            node_numbers.append(nodes)
            adjusted_curves.append(curve)

        #######################################################################
        # Price the index using the original clean premium convention.
        #######################################################################

        # The index contracts have unit notional. For a common discount
        # curve and model, the numerical schedule is shared by all issuers.
        # Use the standard CDS methods for mixed portfolios and final checks.

        discount_curve = adjusted_curves[0].libor_curve
        model = adjusted_curves[0].cds_model
        common_inputs = True

        for curve in adjusted_curves:
            if curve.libor_curve is not discount_curve or curve.cds_model != model:
                common_inputs = False

        if model == CDSModelTypes.OKANE_TURNBULL:
            protection = prot_leg_pv_ot_numba
            premium_leg = rpv01_ot_numba
        elif model == CDSModelTypes.ISDA:
            protection = prot_leg_pv_isda_numba
            premium_leg = rpv01_isda_numba
        else:
            common_inputs = False

        def relative_error(j, use_kernel=False):

            cds = index_contracts[j]
            sum_prot = 0.0
            sum_rpv01 = 0.0

            if use_kernel:

                for curve in adjusted_curves:

                    sum_prot += protection(
                        t_eff, t_mat, discount_times, dfs,
                        curve._times, curve._qs, index_recovery_rate,
                    ) * cds.notional

                    pv01, _ = premium_leg(
                        t_eff, accrued, payment_times, year_fracs,
                        discount_times, dfs, curve._times, curve._qs,
                        start_times, end_times, settlement_df, True,
                    )
                    sum_rpv01 += pv01[CLEAN]

            else:

                for curve in adjusted_curves:
                    sum_prot += cds.prot_leg_pv(value_dt, curve, index_recovery_rate)
                    sum_rpv01 += cds.rpv01(value_dt, curve)[CLEAN]

            prot = sum_prot / num_credits
            premium = index_cpns[j] * sum_rpv01 / num_credits
            target = premium + index_up_fronts[j]

            if not isfinite(prot) or not isfinite(target):
                raise FinError("Nonfinite index PV")

            scale = max(abs(prot), abs(target), abs(premium), 1.0e-12)
            return (prot - target) / scale

        #######################################################################
        # Each trial starts from the same conditional survival probabilities.
        # For a flat forward hazard, Q(t | s) = exp(-h * (t - s)).
        #######################################################################

        def trial_error(multiplier, j):

            for i in range(num_credits):

                curve = adjusted_curves[i]
                qs = original_qs[i]
                start = node_numbers[i][j]
                end = node_numbers[i][j + 1]
                anchor = curve._qs[start]

                for k in range(start + 1, end + 1):
                    conditional_q = qs[k] / qs[start]
                    q = anchor * pow(conditional_q, multiplier)

                    if q <= 0.0:
                        raise FinError("Survival underflow during hazard adjustment")

                    curve.set_q(k, q)

                # Shift the entire remaining curve by the same proportion.
                for k in range(end + 1, len(qs)):
                    q = curve._qs[end] * (qs[k] / qs[end])
                    if q <= 0.0:
                        raise FinError("Survival underflow beyond index maturity")
                    curve.set_q(k, q)

            error = relative_error(j, use_kernel)

            if abs(error) <= tolerance:
                return 0.0

            return error

        #######################################################################
        # Start at the original hazards. Bracket the solution above or below
        # one. Brent's method avoids slow proportional updates at long tenors.
        #######################################################################

        for j in range(num_dates):

            dt = index_maturity_dts[j]
            # Match CDS.rpv01 and CDS.prot_leg_pv exactly. Only survival
            # probabilities change as the hazard multiplier varies.

            use_kernel = common_inputs

            if common_inputs:

                cds = index_contracts[j]
                settle_dt = cds.get_settle_dt(value_dt, None)
                settlement_df = discount_curve.df(settle_dt)

                if not isfinite(settlement_df) or settlement_df <= 0.0:
                    raise FinError("Invalid settlement discount factor")

                effective_dt = cds._get_eff_dt(value_dt, model)
                t_eff = (effective_dt - value_dt) / G_DAYS_IN_YEAR
                t_mat = (dt - value_dt) / G_DAYS_IN_YEAR
                discount_times = discount_curve._times
                dfs = discount_curve._dfs

                (
                    _, _, _, accrued, payment_dts, payment_times,
                    start_times, end_times, year_fracs,
                ) = cds._prepare_rpv01(value_dt)

                if len(payment_dts) == 0:
                    use_kernel = False

            # Cache PV errors for this maturity. When Brent terminates on
            # a new trial within tolerance the curves already hold that trial.
            values = {}
            last_trial = None

            def objective(x):
                nonlocal last_trial

                if x in values:
                    return values[x]

                values[x] = trial_error(x, j)
                last_trial = x
                return values[x]

            error = objective(1.0)

            if error == 0.0:
                continue

            if error > 0.0:
                lower = 0.0
                upper = 1.0
            else:
                lower = 1.0
                upper = 2.0

                for attempt in range(max_iterations):
                    upper_error = objective(upper)
                    if upper_error >= 0.0:
                        break
                    lower = upper
                    upper *= 2.0
                else:
                    raise FinError(f"Cannot bracket hazard multiplier at {dt}")

                if upper_error == 0.0:
                    continue

            try:
                root = brentq(
                    objective, lower, upper, xtol=1.0e-12, maxiter=max_iterations
                )
            except (ValueError, RuntimeError) as exc:
                raise FinError(f"Cannot fit nonnegative hazard multiplier at {dt}") from exc

            if last_trial != root:
                trial_error(root, j)

            if abs(values[root]) > tolerance:
                raise FinError(f"Hazard adjustment failed at {dt}")

        # A rolled payment may depend on the next interval. Check the full
        # set again after the last interval has been calibrated.

        for j in range(num_dates):
            residual = relative_error(j)
            if abs(residual) > tolerance:
                dt = index_maturity_dts[j]
                raise FinError(f"Final index repricing failed at {dt}, error={residual}")

        return adjusted_curves

    ####################################################################################

    def __repr__(self):

        s = label_to_string("OBJECT TYPE", type(self).__name__)
        s += label_to_string("FREQUENCY", self.freq_type)
        s += label_to_string("DAY COUNT", self.accrual_dc_type)
        s += label_to_string("CALENDAR", self.calendar_type)
        s += label_to_string("BUS DAY RULE", self.bus_day_adjust_type)
        s += label_to_string("DATE GEN RULE", self.date_gen_rule_type)
        return s

    ####################################################################################

    def _print(self):
        """Simple print function for backward compatibility."""
        print(self)


########################################################################################
