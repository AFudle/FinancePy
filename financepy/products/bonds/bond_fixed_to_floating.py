##############################################################################
# Copyright (C) 2018-2026 Dominic O'Kane
##############################################################################

from typing import List
import numpy as np
from numba import njit

from ...market.curves.discount_curve import DiscountCurve
from ...market.curves.interpolator import InterpTypes, _uinterpolate
from ...models.bdt_tree import BDTTree
from ...models.bk_tree import BKTree
from ...models.hw_tree import HWTree
from ...models.model import Model
from ...utils.calendar import BusDayAdjustTypes, Calendar, CalendarTypes, DateGenRuleTypes
from ...utils.date import Date
from ...utils.day_count import DayCount, DayCountTypes
from ...utils.error import FinError
from ...utils.frequency import FrequencyTypes, annual_frequency
from ...utils.global_vars import G_DAYS_IN_YEAR
from ...utils.helpers import check_argument_types, label_to_string
from ...utils.math import accrued_interpolator
from ...utils.schedule import Schedule

INTERP_TYPE_VALUE = InterpTypes.FLAT_FWD_RATES.value

########################################################################################


@njit(fastmath=True, cache=True)
def _trinomial_zcb(
    m_start: int,
    m_end: int,
    j_max: int,
    _pu: np.ndarray,
    _pm: np.ndarray,
    _pd: np.ndarray,
    _rt: np.ndarray,
    dt: float,
) -> np.ndarray:
    """Compute risk-free zero-coupon bond prices at every node of step m_start
    maturing at step m_end on a trinomial short-rate tree."""

    num_nodes = _rt.shape[1]
    z_next = np.ones(num_nodes)
    z_curr = np.zeros(num_nodes)

    for m in range(m_end - 1, m_start - 1, -1):
        nm = min(m, j_max)
        for k in range(-nm, nm + 1):
            kn = k + j_max
            df = np.exp(-_rt[m, kn] * dt)
            pu = _pu[kn]
            pm = _pm[kn]
            pd = _pd[kn]

            if k == j_max:
                vu = z_next[kn]
                vm = z_next[kn - 1]
                vd = z_next[kn - 2]
            elif k == -j_max:
                vu = z_next[kn + 2]
                vm = z_next[kn + 1]
                vd = z_next[kn]
            else:
                vu = z_next[kn + 1]
                vm = z_next[kn]
                vd = z_next[kn - 1]

            z_curr[kn] = (pu * vu + pm * vm + pd * vd) * df

        for i in range(num_nodes):
            z_next[i] = z_curr[i]

    return z_next


########################################################################################


@njit(fastmath=True, cache=True)
def _trinomial_fixed_to_floating_tree(
    fixed_cpn_times: np.ndarray,
    fixed_cpn_flows: np.ndarray,
    float_start_times: np.ndarray,
    float_end_times: np.ndarray,
    float_alphas: np.ndarray,
    float_margin: float,
    call_times: np.ndarray,
    call_prices: np.ndarray,
    put_times: np.ndarray,
    put_prices: np.ndarray,
    face: float,
    credit_spread: float,
    t_mat: float,
    _pu: np.ndarray,
    _pm: np.ndarray,
    _pd: np.ndarray,
    _rt: np.ndarray,
    dt: float,
    _tree_times: np.ndarray,
    _df_times: np.ndarray,
    _df_values: np.ndarray,
):
    """Value a callable/puttable fixed-to-floating bond on a trinomial tree
    (HWTree or BKTree). Returns (dirty_price_with_option, dirty_price_pure)."""

    num_time_steps, num_nodes = _rt.shape
    j_max = (num_nodes - 1) // 2
    maturity_step = int(t_mat / dt + 0.50)

    # Map known fixed coupons onto the tree while preserving risky PV
    fixed_tree_flows = np.zeros(num_time_steps)
    last_fixed_step = -1
    for i in range(len(fixed_cpn_times)):
        t_cpn = fixed_cpn_times[i]
        n = int(t_cpn / dt + 0.50)
        ttree = _tree_times[n]
        df_flow = _uinterpolate(t_cpn, _df_times, _df_values, INTERP_TYPE_VALUE)
        df_tree = _uinterpolate(ttree, _df_times, _df_values, INTERP_TYPE_VALUE)
        spread_adj = np.exp(-credit_spread * (t_cpn - ttree))
        fixed_tree_flows[n] += fixed_cpn_flows[i] * (df_flow / df_tree) * spread_adj
        if n > last_fixed_step:
            last_fixed_step = n

    mapped_times = np.array([0.0])
    mapped_amounts = np.array([0.0])
    for n in range(1, num_time_steps):
        if fixed_tree_flows[n] > 0.0:
            mapped_times = np.append(mapped_times, _tree_times[n])
            mapped_amounts = np.append(mapped_amounts, fixed_tree_flows[n])

    accrued = np.zeros(num_time_steps)
    if last_fixed_step > 0:
        for m in range(0, last_fixed_step + 1):
            ttree = _tree_times[m]
            accrued[m] = accrued_interpolator(ttree, mapped_times, mapped_amounts) * face
            if fixed_tree_flows[m] > 0.0:
                accrued[m] = fixed_tree_flows[m] * face

    # Map floating periods onto their reset tree steps
    float_end_at_step = np.full(num_time_steps, -1, dtype=np.int64)
    float_alpha_at_step = np.zeros(num_time_steps)
    for i in range(len(float_start_times)):
        n_start = int(float_start_times[i] / dt + 0.50)
        n_end = int(float_end_times[i] / dt + 0.50)
        if n_end <= n_start:
            n_end = min(n_start + 1, maturity_step)
        float_end_at_step[n_start] = n_end
        float_alpha_at_step[n_start] = float_alphas[i]

    # Map call and put schedules onto the tree
    tree_call_value = np.ones(num_time_steps) * face * 1000.0
    for i in range(len(call_times)):
        n = int(call_times[i] / dt + 0.50)
        tree_call_value[n] = call_prices[i]

    tree_put_value = np.zeros(num_time_steps)
    for i in range(len(put_times)):
        n = int(put_times[i] / dt + 0.50)
        tree_put_value[n] = put_prices[i]

    opt_values = np.zeros((num_time_steps, num_nodes))
    bond_values = np.zeros((num_time_steps, num_nodes))

    # Terminal payoff at maturity
    m = maturity_step
    nm = min(maturity_step, j_max)
    vcall = tree_call_value[m]
    vput = tree_put_value[m]
    vhold = (1.0 + fixed_tree_flows[m]) * face
    vclean = vhold - accrued[m]
    value = min(max(vclean, vput), vcall) + accrued[m]

    for k in range(-nm, nm + 1):
        kn = k + j_max
        bond_values[m, kn] = vhold
        opt_values[m, kn] = value

    # Backward induction from maturity to settlement
    for m in range(maturity_step - 1, -1, -1):
        nm = min(m, j_max)
        flow = fixed_tree_flows[m] * face
        vcall = tree_call_value[m]
        vput = tree_put_value[m]

        n_end = float_end_at_step[m]
        has_float_reset = n_end > m
        if has_float_reset:
            p_rf = _trinomial_zcb(m, n_end, j_max, _pu, _pm, _pd, _rt, dt)
            spread_df = np.exp(-credit_spread * (n_end - m) * dt)
            alpha_f = float_alpha_at_step[m]
        else:
            p_rf = np.zeros(1)
            spread_df = 1.0
            alpha_f = 0.0

        for k in range(-nm, nm + 1):
            kn = k + j_max
            df = np.exp(-(_rt[m, kn] + credit_spread) * dt)
            pu = _pu[kn]
            pm = _pm[kn]
            pd = _pd[kn]

            if k == j_max:
                vu_b = bond_values[m + 1, kn]
                vm_b = bond_values[m + 1, kn - 1]
                vd_b = bond_values[m + 1, kn - 2]
                vu_o = opt_values[m + 1, kn]
                vm_o = opt_values[m + 1, kn - 1]
                vd_o = opt_values[m + 1, kn - 2]
            elif k == -j_max:
                vu_b = bond_values[m + 1, kn + 2]
                vm_b = bond_values[m + 1, kn + 1]
                vd_b = bond_values[m + 1, kn]
                vu_o = opt_values[m + 1, kn + 2]
                vm_o = opt_values[m + 1, kn + 1]
                vd_o = opt_values[m + 1, kn]
            else:
                vu_b = bond_values[m + 1, kn + 1]
                vm_b = bond_values[m + 1, kn]
                vd_b = bond_values[m + 1, kn - 1]
                vu_o = opt_values[m + 1, kn + 1]
                vm_o = opt_values[m + 1, kn]
                vd_o = opt_values[m + 1, kn - 1]

            v_pure = (pu * vu_b + pm * vm_b + pd * vd_b) * df
            v_hold = (pu * vu_o + pm * vm_o + pd * vd_o) * df

            if has_float_reset:
                p_val = p_rf[kn]
                float_pv = spread_df * (1.0 - p_val + float_margin * alpha_f * p_val) * face
                v_pure += float_pv
                v_hold += float_pv

            v_pure += flow
            v_hold += flow

            v_clean = v_hold - accrued[m]
            opt_values[m, kn] = min(max(v_clean, vput), vcall) + accrued[m]
            bond_values[m, kn] = v_pure

    return (opt_values[0, j_max], bond_values[0, j_max])


########################################################################################


@njit(fastmath=True, cache=True)
def _binomial_zcb(
    m_start: int,
    m_end: int,
    _rt: np.ndarray,
    dt: float,
) -> np.ndarray:
    """Compute risk-free zero-coupon bond prices at every node of step m_start
    maturing at step m_end on a binomial short-rate tree (BDTTree)."""

    num_nodes = _rt.shape[1]
    z_next = np.ones(num_nodes)
    z_curr = np.zeros(num_nodes)

    for m in range(m_end - 1, m_start - 1, -1):
        for k in range(0, m + 1):
            df = np.exp(-_rt[m, k] * dt)
            z_curr[k] = 0.5 * (z_next[k + 1] + z_next[k]) * df
        for i in range(m + 1):
            z_next[i] = z_curr[i]

    return z_next


########################################################################################


@njit(fastmath=True, cache=True)
def _binomial_fixed_to_floating_tree(
    fixed_cpn_times: np.ndarray,
    fixed_cpn_flows: np.ndarray,
    float_start_times: np.ndarray,
    float_end_times: np.ndarray,
    float_alphas: np.ndarray,
    float_margin: float,
    call_times: np.ndarray,
    call_prices: np.ndarray,
    put_times: np.ndarray,
    put_prices: np.ndarray,
    face: float,
    credit_spread: float,
    t_mat: float,
    _rt: np.ndarray,
    dt: float,
    _tree_times: np.ndarray,
    _df_times: np.ndarray,
    _df_values: np.ndarray,
):
    """Value a callable/puttable fixed-to-floating bond on a binomial tree
    (BDTTree). Returns (dirty_price_with_option, dirty_price_pure)."""

    num_time_steps, num_nodes = _rt.shape
    maturity_step = int(t_mat / dt + 0.50)

    fixed_tree_flows = np.zeros(num_time_steps)
    last_fixed_step = -1
    for i in range(len(fixed_cpn_times)):
        t_cpn = fixed_cpn_times[i]
        n = int(t_cpn / dt + 0.50)
        ttree = _tree_times[n]
        df_flow = _uinterpolate(t_cpn, _df_times, _df_values, INTERP_TYPE_VALUE)
        df_tree = _uinterpolate(ttree, _df_times, _df_values, INTERP_TYPE_VALUE)
        spread_adj = np.exp(-credit_spread * (t_cpn - ttree))
        fixed_tree_flows[n] += fixed_cpn_flows[i] * (df_flow / df_tree) * spread_adj
        if n > last_fixed_step:
            last_fixed_step = n

    mapped_times = np.array([0.0])
    mapped_amounts = np.array([0.0])
    for n in range(1, num_time_steps):
        if fixed_tree_flows[n] > 0.0:
            mapped_times = np.append(mapped_times, _tree_times[n])
            mapped_amounts = np.append(mapped_amounts, fixed_tree_flows[n])

    accrued = np.zeros(num_time_steps)
    if last_fixed_step > 0:
        for m in range(0, last_fixed_step + 1):
            ttree = _tree_times[m]
            accrued[m] = accrued_interpolator(ttree, mapped_times, mapped_amounts) * face
            if fixed_tree_flows[m] > 0.0:
                accrued[m] = fixed_tree_flows[m] * face

    float_end_at_step = np.full(num_time_steps, -1, dtype=np.int64)
    float_alpha_at_step = np.zeros(num_time_steps)
    for i in range(len(float_start_times)):
        n_start = int(float_start_times[i] / dt + 0.50)
        n_end = int(float_end_times[i] / dt + 0.50)
        if n_end <= n_start:
            n_end = min(n_start + 1, maturity_step)
        float_end_at_step[n_start] = n_end
        float_alpha_at_step[n_start] = float_alphas[i]

    tree_call_value = np.ones(num_time_steps) * face * 1000.0
    for i in range(len(call_times)):
        n = int(call_times[i] / dt + 0.50)
        tree_call_value[n] = call_prices[i]

    tree_put_value = np.zeros(num_time_steps)
    for i in range(len(put_times)):
        n = int(put_times[i] / dt + 0.50)
        tree_put_value[n] = put_prices[i]

    opt_values = np.zeros((num_time_steps, num_nodes))
    bond_values = np.zeros((num_time_steps, num_nodes))

    m = maturity_step
    vcall = tree_call_value[m]
    vput = tree_put_value[m]
    vhold = (1.0 + fixed_tree_flows[m]) * face
    vclean = vhold - accrued[m]
    value = min(max(vclean, vput), vcall) + accrued[m]

    for k in range(0, m + 1):
        bond_values[m, k] = vhold
        opt_values[m, k] = value

    for m in range(maturity_step - 1, -1, -1):
        flow = fixed_tree_flows[m] * face
        vcall = tree_call_value[m]
        vput = tree_put_value[m]

        n_end = float_end_at_step[m]
        has_float_reset = n_end > m
        if has_float_reset:
            p_rf = _binomial_zcb(m, n_end, _rt, dt)
            spread_df = np.exp(-credit_spread * (n_end - m) * dt)
            alpha_f = float_alpha_at_step[m]
        else:
            p_rf = np.zeros(1)
            spread_df = 1.0
            alpha_f = 0.0

        for k in range(0, m + 1):
            df = np.exp(-(_rt[m, k] + credit_spread) * dt)
            v_pure = 0.5 * (bond_values[m + 1, k + 1] + bond_values[m + 1, k]) * df
            v_hold = 0.5 * (opt_values[m + 1, k + 1] + opt_values[m + 1, k]) * df

            if has_float_reset:
                p_val = p_rf[k]
                float_pv = spread_df * (1.0 - p_val + float_margin * alpha_f * p_val) * face
                v_pure += float_pv
                v_hold += float_pv

            v_pure += flow
            v_hold += flow

            v_clean = v_hold - accrued[m]
            opt_values[m, k] = min(max(v_clean, vput), vcall) + accrued[m]
            bond_values[m, k] = v_pure

    return (opt_values[0, 0], bond_values[0, 0])


########################################################################################


class BondFixedToFloating:
    """Class for callable/puttable fixed-to-floating (Tier 1 / hybrid-style)
    bonds that pay a fixed coupon from issue_dt to switch_dt and then pay a
    floating reference rate plus a quoted margin from switch_dt to maturity_dt,
    with optional embedded call and put schedules."""

    def __init__(
        self,
        issue_dt: Date,
        switch_dt: Date,
        maturity_dt: Date,
        fixed_cpn: float,
        fixed_freq_type: FrequencyTypes,
        fixed_dc_type: DayCountTypes,
        float_margin: float,
        float_freq_type: FrequencyTypes,
        float_dc_type: DayCountTypes,
        call_dts: List[Date] | None = None,
        call_prices: np.ndarray | List[float] | None = None,
        put_dts: List[Date] | None = None,
        put_prices: np.ndarray | List[float] | None = None,
        calendar_type: CalendarTypes = CalendarTypes.WEEKEND,
        bus_day_adjust_type: BusDayAdjustTypes = BusDayAdjustTypes.FOLLOWING,
    ) -> None:
        """Create a BondFixedToFloating object.

        Parameters
        ----------
        issue_dt : Date
            Bond issue date.
        switch_dt : Date
            Date on which the bond switches from fixed to floating coupons.
            Must satisfy issue_dt <= switch_dt <= maturity_dt.
        maturity_dt : Date
            Final maturity date (strictly after issue_dt).
        fixed_cpn : float
            Annualised fixed coupon rate (e.g. 0.055 for 5.50%).
        fixed_freq_type : FrequencyTypes
            Coupon frequency during the fixed-rate period.
        fixed_dc_type : DayCountTypes
            Accrual day count convention during the fixed-rate period.
        float_margin : float
            Quoted margin / spread over the floating reference rate
            (e.g. 0.025 for +250 bp).
        float_freq_type : FrequencyTypes
            Coupon frequency during the floating-rate period.
        float_dc_type : DayCountTypes
            Accrual day count convention during the floating-rate period.
        call_dts : list[Date] | None
            Increasing list of call dates on or before maturity_dt.
        call_prices : np.ndarray | list[float] | None
            Clean call prices per 100 par corresponding to call_dts.
        put_dts : list[Date] | None
            Increasing list of put dates on or before maturity_dt.
        put_prices : np.ndarray | list[float] | None
            Clean put prices per 100 par corresponding to put_dts.
        calendar_type : CalendarTypes
            Holiday calendar for payment date adjustment.
        bus_day_adjust_type : BusDayAdjustTypes
            Business day adjustment convention for payment dates.
        """

        check_argument_types(self.__init__, locals())

        if issue_dt >= maturity_dt:
            raise FinError("Issue date must be before maturity date.")
        if switch_dt < issue_dt or switch_dt > maturity_dt:
            raise FinError("Switch date must lie between issue date and maturity date.")

        call_dts = [] if call_dts is None else list(call_dts)
        put_dts = [] if put_dts is None else list(put_dts)
        call_prices_arr = (
            np.array([], dtype=float)
            if call_prices is None
            else np.asarray(call_prices, dtype=float)
        )
        put_prices_arr = (
            np.array([], dtype=float)
            if put_prices is None
            else np.asarray(put_prices, dtype=float)
        )

        self._validate_option_schedule(call_dts, call_prices_arr, maturity_dt, "Call")
        self._validate_option_schedule(put_dts, put_prices_arr, maturity_dt, "Put")

        self.issue_dt = issue_dt
        self.switch_dt = switch_dt
        self.maturity_dt = maturity_dt

        self.fixed_cpn = float(fixed_cpn)
        self.fixed_freq_type = fixed_freq_type
        self.fixed_freq = annual_frequency(fixed_freq_type)
        self.fixed_dc_type = fixed_dc_type

        self.float_margin = float(float_margin)
        self.float_freq_type = float_freq_type
        self.float_freq = annual_frequency(float_freq_type)
        self.float_dc_type = float_dc_type

        self.call_dts = call_dts
        self.call_prices = call_prices_arr
        self.put_dts = put_dts
        self.put_prices = put_prices_arr

        self.calendar_type = calendar_type
        self.bus_day_adjust_type = bus_day_adjust_type
        self.par = 100.0

        self.fixed_cpn_dts: List[Date] = []
        self.fixed_payment_dts: List[Date] = []
        self.float_cpn_dts: List[Date] = []
        self.float_payment_dts: List[Date] = []
        self.cpn_dts: List[Date] = []
        self.payment_dts: List[Date] = []

        self._build_schedules()

    ####################################################################################

    @staticmethod
    def _validate_option_schedule(
        dts: List[Date],
        prices: np.ndarray,
        maturity_dt: Date,
        label: str,
    ) -> None:
        if len(dts) != len(prices):
            raise FinError(f"Number of {label.lower()} dates and {label.lower()} prices not the same")

        for i, dt in enumerate(dts):
            if dt > maturity_dt:
                raise FinError(f"{label} date after bond maturity date")
            if i > 0 and dt <= dts[i - 1]:
                raise FinError(f"{label} dates not increasing")

        for px in prices:
            if px < 0.0:
                raise FinError(f"{label} price must be positive.")

    ####################################################################################

    def _build_schedules(self) -> None:
        """Build unadjusted accrual schedules and business-day-adjusted payment
        schedules for both the fixed and floating legs."""

        cal = Calendar(self.calendar_type)

        if self.switch_dt > self.issue_dt:
            self.fixed_cpn_dts = Schedule(
                self.issue_dt,
                self.switch_dt,
                self.fixed_freq_type,
                CalendarTypes.NONE,
                BusDayAdjustTypes.NONE,
                DateGenRuleTypes.BACKWARD,
                end_of_month=self.switch_dt.is_eom(),
            ).generate()
            self.fixed_payment_dts = [self.fixed_cpn_dts[0]] + [
                cal.adjust(dt, self.bus_day_adjust_type) for dt in self.fixed_cpn_dts[1:]
            ]

        if self.maturity_dt > self.switch_dt:
            self.float_cpn_dts = Schedule(
                self.switch_dt,
                self.maturity_dt,
                self.float_freq_type,
                CalendarTypes.NONE,
                BusDayAdjustTypes.NONE,
                DateGenRuleTypes.BACKWARD,
                end_of_month=self.maturity_dt.is_eom(),
            ).generate()
            self.float_payment_dts = [self.float_cpn_dts[0]] + [
                cal.adjust(dt, self.bus_day_adjust_type) for dt in self.float_cpn_dts[1:]
            ]

        if self.fixed_cpn_dts and self.float_cpn_dts:
            self.cpn_dts = self.fixed_cpn_dts + self.float_cpn_dts[1:]
            self.payment_dts = self.fixed_payment_dts + self.float_payment_dts[1:]
        elif self.fixed_cpn_dts:
            self.cpn_dts = list(self.fixed_cpn_dts)
            self.payment_dts = list(self.fixed_payment_dts)
        else:
            self.cpn_dts = list(self.float_cpn_dts)
            self.payment_dts = list(self.float_payment_dts)

    ####################################################################################

    def _project_current_float_rate(
        self,
        settle_dt: Date,
        pcd: Date,
        ncd: Date,
        index_curve: DiscountCurve,
    ) -> float:
        """Estimate the current floating coupon rate (including margin) from the
        index curve when next_float_cpn is not supplied explicitly."""

        dc = DayCount(self.float_dc_type)
        start_dt = pcd if pcd >= index_curve.anchor_dt else settle_dt
        alpha, _, _ = dc.year_frac(start_dt, ncd, ncd, self.float_freq_type)
        if alpha <= 0.0:
            return self.float_margin
        df_start = index_curve.df(start_dt)
        df_end = index_curve.df(ncd)
        fwd_rate = (df_start / df_end - 1.0) / alpha
        return float(fwd_rate + self.float_margin)

    ####################################################################################

    def accrued_interest(
        self,
        settle_dt: Date,
        face: float = 100.0,
        next_float_cpn: float | None = None,
    ) -> float:
        """Calculate accrued interest for the coupon period containing settle_dt.

        During the floating period, supply next_float_cpn (total annualised
        coupon rate including margin) when settle_dt falls strictly between
        coupon dates.
        """

        if settle_dt < self.issue_dt:
            raise FinError("Settlement date falls before issue date.")
        if settle_dt > self.maturity_dt:
            raise FinError("Settlement date falls after maturity date.")
        if settle_dt == self.maturity_dt:
            return 0.0

        if settle_dt < self.switch_dt:
            dc = DayCount(self.fixed_dc_type)
            for i in range(1, len(self.fixed_cpn_dts)):
                if self.fixed_cpn_dts[i] > settle_dt:
                    pcd = self.fixed_cpn_dts[i - 1]
                    ncd = self.fixed_cpn_dts[i]
                    acc_factor, _, _ = dc.year_frac(pcd, settle_dt, ncd, self.fixed_freq_type)
                    return float(acc_factor * self.fixed_cpn * face)
        else:
            dc = DayCount(self.float_dc_type)
            for i in range(1, len(self.float_cpn_dts)):
                if self.float_cpn_dts[i] > settle_dt:
                    pcd = self.float_cpn_dts[i - 1]
                    ncd = self.float_cpn_dts[i]
                    if settle_dt == pcd:
                        return 0.0
                    if next_float_cpn is None:
                        raise FinError(
                            "next_float_cpn must be provided for accrued interest "
                            "between floating coupon dates."
                        )
                    acc_factor, _, _ = dc.year_frac(pcd, settle_dt, ncd, self.float_freq_type)
                    return float(acc_factor * next_float_cpn * face)

        return 0.0

    ####################################################################################

    def dirty_price_from_curves(
        self,
        settle_dt: Date,
        discount_curve: DiscountCurve,
        index_curve: DiscountCurve | None = None,
        next_float_cpn: float | None = None,
    ) -> float:
        """Calculate the pure (non-callable) dirty price of the fixed-to-floating
        bond using discount_curve for discounting and index_curve (defaults to
        discount_curve) for projecting forward floating rates."""

        if settle_dt < self.issue_dt:
            raise FinError("Settlement date falls before issue date.")
        if settle_dt > self.maturity_dt:
            raise FinError("Settlement date falls after maturity date.")
        if settle_dt < discount_curve.anchor_dt:
            raise FinError("Bond settles before discount curve anchor date.")

        idx_curve = discount_curve if index_curve is None else index_curve
        df_settle = float(discount_curve.df(settle_dt))
        pv = 0.0

        # Fixed leg coupons
        if self.fixed_cpn_dts:
            fixed_flow = self.fixed_cpn / self.fixed_freq
            for cpn_dt, pmt_dt in zip(self.fixed_cpn_dts[1:], self.fixed_payment_dts[1:]):
                if cpn_dt > settle_dt:
                    pv += fixed_flow * float(discount_curve.df(pmt_dt))

        # Floating leg coupons
        if self.float_cpn_dts:
            dc_float = DayCount(self.float_dc_type)
            for i in range(1, len(self.float_cpn_dts)):
                pcd = self.float_cpn_dts[i - 1]
                ncd = self.float_cpn_dts[i]
                pmt_dt = self.float_payment_dts[i]
                if ncd <= settle_dt:
                    continue

                alpha, _, _ = dc_float.year_frac(pcd, ncd, ncd, self.float_freq_type)
                if pcd <= settle_dt:
                    if next_float_cpn is not None:
                        cpn_rate = next_float_cpn
                    else:
                        cpn_rate = self._project_current_float_rate(
                            settle_dt, pcd, ncd, idx_curve
                        )
                else:
                    df_start = float(idx_curve.df(pcd))
                    df_end = float(idx_curve.df(ncd))
                    fwd_rate = (df_start / df_end - 1.0) / alpha
                    cpn_rate = fwd_rate + self.float_margin

                pv += cpn_rate * alpha * float(discount_curve.df(pmt_dt))

        # Principal repayment at maturity
        if self.maturity_dt > settle_dt:
            pv += float(discount_curve.df(self.payment_dts[-1]))

        return (pv / df_settle) * self.par

    ####################################################################################

    def clean_price_from_curves(
        self,
        settle_dt: Date,
        discount_curve: DiscountCurve,
        index_curve: DiscountCurve | None = None,
        next_float_cpn: float | None = None,
    ) -> float:
        """Calculate the pure (non-callable) clean price of the fixed-to-floating
        bond from discount and index curves."""

        dirty = self.dirty_price_from_curves(
            settle_dt, discount_curve, index_curve, next_float_cpn
        )

        # If in a floating period with no explicit fixing, use the same projected rate
        eff_next_cpn = next_float_cpn
        if eff_next_cpn is None and settle_dt >= self.switch_dt and settle_dt < self.maturity_dt:
            idx_curve = discount_curve if index_curve is None else index_curve
            for i in range(1, len(self.float_cpn_dts)):
                if self.float_cpn_dts[i] > settle_dt:
                    pcd = self.float_cpn_dts[i - 1]
                    ncd = self.float_cpn_dts[i]
                    if settle_dt > pcd:
                        eff_next_cpn = self._project_current_float_rate(
                            settle_dt, pcd, ncd, idx_curve
                        )
                    break

        accrued = self.accrued_interest(settle_dt, self.par, eff_next_cpn)
        return dirty - accrued

    ####################################################################################

    def value(
        self,
        settle_dt: Date,
        discount_curve: DiscountCurve,
        model: Model,
        credit_spread: float = 0.0,
        next_float_cpn: float | None = None,
    ) -> tuple[float, float]:
        """Value the callable/puttable fixed-to-floating bond on a short-rate
        tree (HWTree, BKTree, or BDTTree).

        Parameters
        ----------
        settle_dt : Date
            Bond settlement date.
        discount_curve : DiscountCurve
            Risk-free discount curve used to calibrate the short-rate tree and
            project floating reference rates.
        model : Model
            Short-rate tree model (HWTree, BKTree, or BDTTree).
        credit_spread : float
            Flat continuously compounded credit spread added to the tree short
            rate when discounting bond cash flows (default 0.0).
        next_float_cpn : float | None
            Known annualised coupon rate (including margin) for the current
            floating period when settle_dt is on or after switch_dt.

        Returns
        -------
        tuple[float, float]
            (dirty_price_with_option, dirty_price_pure) per 100 par.
        """

        if settle_dt < self.issue_dt:
            raise FinError("Settlement date falls before issue date.")
        if settle_dt >= self.maturity_dt:
            raise FinError("Settlement date must be before maturity date.")

        fixed_cpn_times_list: List[float] = []
        fixed_cpn_flows_list: List[float] = []

        if self.fixed_cpn_dts:
            fixed_flow = self.fixed_cpn / self.fixed_freq
            for cpn_dt, pmt_dt in zip(self.fixed_cpn_dts[1:], self.fixed_payment_dts[1:]):
                if cpn_dt > settle_dt:
                    fixed_cpn_times_list.append((pmt_dt - settle_dt) / G_DAYS_IN_YEAR)
                    fixed_cpn_flows_list.append(fixed_flow)

        float_start_times_list: List[float] = []
        float_end_times_list: List[float] = []
        float_alphas_list: List[float] = []

        if self.float_cpn_dts:
            dc_float = DayCount(self.float_dc_type)
            for i in range(1, len(self.float_cpn_dts)):
                pcd = self.float_cpn_dts[i - 1]
                ncd = self.float_cpn_dts[i]
                pmt_dt = self.float_payment_dts[i]
                if ncd <= settle_dt:
                    continue

                alpha, _, _ = dc_float.year_frac(pcd, ncd, ncd, self.float_freq_type)
                if pcd < settle_dt or (pcd == settle_dt and next_float_cpn is not None):
                    if next_float_cpn is not None:
                        cpn_rate = next_float_cpn
                    else:
                        cpn_rate = self._project_current_float_rate(
                            settle_dt, pcd, ncd, discount_curve
                        )
                    fixed_cpn_times_list.append((pmt_dt - settle_dt) / G_DAYS_IN_YEAR)
                    fixed_cpn_flows_list.append(cpn_rate * alpha)
                else:
                    reset_pmt_dt = self.float_payment_dts[i - 1]
                    t_start = max(0.0, (reset_pmt_dt - settle_dt) / G_DAYS_IN_YEAR)
                    t_end = (pmt_dt - settle_dt) / G_DAYS_IN_YEAR
                    float_start_times_list.append(t_start)
                    float_end_times_list.append(t_end)
                    float_alphas_list.append(alpha)

        fixed_cpn_times = np.array(fixed_cpn_times_list, dtype=float)
        fixed_cpn_flows = np.array(fixed_cpn_flows_list, dtype=float)
        float_start_times = np.array(float_start_times_list, dtype=float)
        float_end_times = np.array(float_end_times_list, dtype=float)
        float_alphas = np.array(float_alphas_list, dtype=float)

        call_times = np.array(
            [(dt - settle_dt) / G_DAYS_IN_YEAR for dt in self.call_dts if dt > settle_dt],
            dtype=float,
        )
        call_prices = np.array(
            [px for dt, px in zip(self.call_dts, self.call_prices) if dt > settle_dt],
            dtype=float,
        )

        put_times = np.array(
            [(dt - settle_dt) / G_DAYS_IN_YEAR for dt in self.put_dts if dt > settle_dt],
            dtype=float,
        )
        put_prices = np.array(
            [px for dt, px in zip(self.put_dts, self.put_prices) if dt > settle_dt],
            dtype=float,
        )

        t_mat = (self.payment_dts[-1] - settle_dt) / G_DAYS_IN_YEAR
        df_times, df_values = discount_curve.tree_dfs(t_mat, settle_dt)

        if isinstance(model, (HWTree, BKTree)):
            def _run_tree() -> tuple[float, float]:
                model.build_tree(t_mat, df_times, df_values)
                rt = model.r_t if isinstance(model, HWTree) else model.rt
                return _trinomial_fixed_to_floating_tree(
                    fixed_cpn_times,
                    fixed_cpn_flows,
                    float_start_times,
                    float_end_times,
                    float_alphas,
                    self.float_margin,
                    call_times,
                    call_prices,
                    put_times,
                    put_prices,
                    self.par,
                    float(credit_spread),
                    t_mat,
                    model.pu,
                    model.pm,
                    model.pd,
                    rt,
                    model.dt,
                    model.tree_times,
                    model.df_times,
                    model.dfs,
                )
        elif isinstance(model, BDTTree):
            def _run_tree() -> tuple[float, float]:
                model.build_tree(t_mat, df_times, df_values)
                return _binomial_fixed_to_floating_tree(
                    fixed_cpn_times,
                    fixed_cpn_flows,
                    float_start_times,
                    float_end_times,
                    float_alphas,
                    self.float_margin,
                    call_times,
                    call_prices,
                    put_times,
                    put_prices,
                    self.par,
                    float(credit_spread),
                    t_mat,
                    model.rt,
                    model._dt,
                    model._tree_times,
                    model._df_times,
                    model._df_values,
                )
        else:
            raise FinError("Unknown model type. Expected HWTree, BKTree, or BDTTree.")

        v1 = _run_tree()
        model.num_time_steps += 1
        try:
            v2 = _run_tree()
        finally:
            model.num_time_steps -= 1

        v_bond_with_option = 0.5 * (v1[0] + v2[0])
        v_bond_pure = 0.5 * (v1[1] + v2[1])
        return (float(v_bond_with_option), float(v_bond_pure))

    ####################################################################################

    def __repr__(self) -> str:
        s = label_to_string("OBJECT TYPE", type(self).__name__)
        s += label_to_string("ISSUE DATE", self.issue_dt)
        s += label_to_string("SWITCH DATE", self.switch_dt)
        s += label_to_string("MATURITY DATE", self.maturity_dt)
        s += label_to_string("FIXED COUPON", self.fixed_cpn)
        s += label_to_string("FIXED FREQUENCY", self.fixed_freq_type)
        s += label_to_string("FIXED DAY COUNT", self.fixed_dc_type)
        s += label_to_string("FLOAT MARGIN", self.float_margin * 10000.0, " bp\n")
        s += label_to_string("FLOAT FREQUENCY", self.float_freq_type)
        s += label_to_string("FLOAT DAY COUNT", self.float_dc_type)

        s += label_to_string("NUM CALL DATES", len(self.call_dts))
        for dt, px in zip(self.call_dts, self.call_prices):
            s += f"{str(dt):>12s} {px:12.6f}\n"

        s += label_to_string("NUM PUT DATES", len(self.put_dts))
        for dt, px in zip(self.put_dts, self.put_prices):
            s += f"{str(dt):>12s} {px:12.6f}\n"

        return s

    ####################################################################################

    def _print(self) -> None:
        print(self)


########################################################################################
