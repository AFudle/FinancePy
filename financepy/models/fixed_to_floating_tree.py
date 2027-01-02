##############################################################################
# Copyright (C) 2018-2026 Dominic O'Kane
##############################################################################

"""Short-rate tree valuation of callable and puttable fixed-to-floating bonds.

The bond pays known coupons (the fixed leg, plus any floating coupon that has
already been fixed) and then floating coupons of reference rate plus a quoted
margin. The rollback works on a tree that has already been built by HWTree or
BKTree (trinomial) or BDTTree (binomial).

A floating period that resets at tree step m and pays at step n is valued at
the reset node from the risk-free zero-coupon bond price P(m, n) at that node:

    float_pv = exp(-s * (n - m) * dt) * (1 - P + margin * alpha * P) * face

where s is the flat credit spread and alpha is the accrual factor. With s = 0
and margin = 0 this is the par value of a floating rate note. The credit
spread is added to the short rate when discounting the bond's own cash flows,
but not when computing P, because the reference rate is a risk-free rate.

The functions take only floats, integers and NumPy arrays so that they can be
called without the BondFixedToFloating product class.
"""

import numpy as np
from numba import njit

from ..market.curves.interpolator import InterpTypes, _uinterpolate
from ..utils.error import FinError
from ..utils.math import accrued_interpolator
from .bdt_tree import BDTTree
from .bk_tree import BKTree
from .hw_tree import HWTree

INTERP_TYPE_VALUE = InterpTypes.FLAT_FWD_RATES.value

# Call price used on tree steps with no call date, so the call never binds
NO_CALL_PRICE_MULTIPLE = 1000.0

########################################################################################


@njit(fastmath=True, cache=True)
def zcb_trinomial_tree(
    m_start: int,
    m_end: int,
    j_max: int,
    pu: np.ndarray,
    pm: np.ndarray,
    pd: np.ndarray,
    r_t: np.ndarray,
    dt: float,
) -> np.ndarray:
    """Return the risk-free price at every node of tree step m_start of a
    zero-coupon bond paying 1 at tree step m_end, on a trinomial short-rate
    tree (HWTree or BKTree).

    The result has one entry per node column of r_t. Node k (from -j_max to
    j_max) is at index k + j_max. Entries for nodes not yet reached at step
    m_start are not meaningful."""

    num_nodes = r_t.shape[1]
    z_next = np.ones(num_nodes)
    z_curr = np.zeros(num_nodes)

    for m in range(m_end - 1, m_start - 1, -1):
        nm = min(m, j_max)
        for k in range(-nm, nm + 1):
            kn = k + j_max
            df = np.exp(-r_t[m, kn] * dt)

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

            z_curr[kn] = (pu[kn] * vu + pm[kn] * vm + pd[kn] * vd) * df

        for i in range(num_nodes):
            z_next[i] = z_curr[i]

    return z_next


########################################################################################


@njit(fastmath=True, cache=True)
def zcb_binomial_tree(
    m_start: int,
    m_end: int,
    r_t: np.ndarray,
    dt: float,
) -> np.ndarray:
    """Return the risk-free price at every node of tree step m_start of a
    zero-coupon bond paying 1 at tree step m_end, on a recombining binomial
    short-rate tree with probability one half on each branch (BDTTree).

    Node k (from 0 to m_start) is at index k."""

    num_nodes = r_t.shape[1]
    z_next = np.ones(num_nodes)
    z_curr = np.zeros(num_nodes)

    for m in range(m_end - 1, m_start - 1, -1):
        for k in range(0, m + 1):
            df = np.exp(-r_t[m, k] * dt)
            z_curr[k] = 0.5 * (z_next[k + 1] + z_next[k]) * df
        for i in range(m + 1):
            z_next[i] = z_curr[i]

    return z_next


########################################################################################


@njit(fastmath=True, cache=True)
def _map_flows_to_tree(
    fixed_cpn_times: np.ndarray,
    fixed_cpn_flows: np.ndarray,
    float_start_times: np.ndarray,
    float_end_times: np.ndarray,
    float_alphas: np.ndarray,
    call_times: np.ndarray,
    call_prices: np.ndarray,
    put_times: np.ndarray,
    put_prices: np.ndarray,
    face: float,
    credit_spread: float,
    maturity_step: int,
    num_time_steps: int,
    dt: float,
    tree_times: np.ndarray,
    df_times: np.ndarray,
    df_values: np.ndarray,
):
    """Put the bond's cash flows, floating periods and exercise prices on the
    tree steps. This does not depend on the shape of the tree."""

    # Map known coupons onto the tree while preserving their risky PV
    fixed_tree_flows = np.zeros(num_time_steps)
    last_fixed_step = -1
    for i in range(len(fixed_cpn_times)):
        t_cpn = fixed_cpn_times[i]
        n = int(t_cpn / dt + 0.50)
        ttree = tree_times[n]
        df_flow = _uinterpolate(t_cpn, df_times, df_values, INTERP_TYPE_VALUE)
        df_tree = _uinterpolate(ttree, df_times, df_values, INTERP_TYPE_VALUE)
        spread_adj = np.exp(-credit_spread * (t_cpn - ttree))
        fixed_tree_flows[n] += fixed_cpn_flows[i] * (df_flow / df_tree) * spread_adj
        if n > last_fixed_step:
            last_fixed_step = n

    # Accrued interest at each tree step, for the clean exercise comparison
    mapped_times = np.array([0.0])
    mapped_amounts = np.array([0.0])
    for n in range(1, num_time_steps):
        if fixed_tree_flows[n] > 0.0:
            mapped_times = np.append(mapped_times, tree_times[n])
            mapped_amounts = np.append(mapped_amounts, fixed_tree_flows[n])

    accrued = np.zeros(num_time_steps)
    if last_fixed_step > 0:
        for m in range(0, last_fixed_step + 1):
            ttree = tree_times[m]
            accrued[m] = accrued_interpolator(ttree, mapped_times, mapped_amounts) * face
            if fixed_tree_flows[m] > 0.0:
                accrued[m] = fixed_tree_flows[m] * face

    # Map each floating period onto its reset step
    float_end_at_step = np.full(num_time_steps, -1, dtype=np.int64)
    float_alpha_at_step = np.zeros(num_time_steps)
    for i in range(len(float_start_times)):
        n_start = int(float_start_times[i] / dt + 0.50)
        n_end = int(float_end_times[i] / dt + 0.50)
        if n_end <= n_start:
            n_end = min(n_start + 1, maturity_step)
        float_end_at_step[n_start] = n_end
        float_alpha_at_step[n_start] = float_alphas[i]

    # Map the call and put schedules onto the tree
    tree_call_value = np.ones(num_time_steps) * face * NO_CALL_PRICE_MULTIPLE
    for i in range(len(call_times)):
        n = int(call_times[i] / dt + 0.50)
        tree_call_value[n] = call_prices[i]

    tree_put_value = np.zeros(num_time_steps)
    for i in range(len(put_times)):
        n = int(put_times[i] / dt + 0.50)
        tree_put_value[n] = put_prices[i]

    return (
        fixed_tree_flows,
        accrued,
        float_end_at_step,
        float_alpha_at_step,
        tree_call_value,
        tree_put_value,
    )


########################################################################################


@njit(fastmath=True, cache=True)
def fixed_to_floating_trinomial_tree(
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
    pu: np.ndarray,
    pm: np.ndarray,
    pd: np.ndarray,
    r_t: np.ndarray,
    dt: float,
    tree_times: np.ndarray,
    df_times: np.ndarray,
    df_values: np.ndarray,
):
    """Value a callable/puttable fixed-to-floating bond by backward induction
    on a trinomial short-rate tree that has already been built (HWTree or
    BKTree).

    Times are in years from the valuation date. fixed_cpn_flows are coupon
    amounts per unit face, floating periods are given by their start and end
    times and accrual factors, and call and put prices are clean prices in
    the same units as face. The credit spread is a flat continuously
    compounded spread added to the short rate when discounting.

    Returns (dirty_price_with_option, dirty_price_pure)."""

    num_time_steps, num_nodes = r_t.shape
    j_max = (num_nodes - 1) // 2
    maturity_step = int(t_mat / dt + 0.50)

    (
        fixed_tree_flows,
        accrued,
        float_end_at_step,
        float_alpha_at_step,
        tree_call_value,
        tree_put_value,
    ) = _map_flows_to_tree(
        fixed_cpn_times,
        fixed_cpn_flows,
        float_start_times,
        float_end_times,
        float_alphas,
        call_times,
        call_prices,
        put_times,
        put_prices,
        face,
        credit_spread,
        maturity_step,
        num_time_steps,
        dt,
        tree_times,
        df_times,
        df_values,
    )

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

    # Backward induction from maturity to the valuation date
    for m in range(maturity_step - 1, -1, -1):
        nm = min(m, j_max)
        flow = fixed_tree_flows[m] * face
        vcall = tree_call_value[m]
        vput = tree_put_value[m]

        n_end = float_end_at_step[m]
        has_float_reset = n_end > m
        if has_float_reset:
            p_rf = zcb_trinomial_tree(m, n_end, j_max, pu, pm, pd, r_t, dt)
            spread_df = np.exp(-credit_spread * (n_end - m) * dt)
            alpha_f = float_alpha_at_step[m]
        else:
            p_rf = np.zeros(1)
            spread_df = 1.0
            alpha_f = 0.0

        for k in range(-nm, nm + 1):
            kn = k + j_max
            df = np.exp(-(r_t[m, kn] + credit_spread) * dt)
            p_u = pu[kn]
            p_m = pm[kn]
            p_d = pd[kn]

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

            v_pure = (p_u * vu_b + p_m * vm_b + p_d * vd_b) * df
            v_hold = (p_u * vu_o + p_m * vm_o + p_d * vd_o) * df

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
def fixed_to_floating_binomial_tree(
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
    r_t: np.ndarray,
    dt: float,
    tree_times: np.ndarray,
    df_times: np.ndarray,
    df_values: np.ndarray,
):
    """Value a callable/puttable fixed-to-floating bond by backward induction
    on a binomial short-rate tree that has already been built (BDTTree). The
    inputs are as for fixed_to_floating_trinomial_tree.

    Returns (dirty_price_with_option, dirty_price_pure)."""

    num_time_steps, num_nodes = r_t.shape
    maturity_step = int(t_mat / dt + 0.50)

    (
        fixed_tree_flows,
        accrued,
        float_end_at_step,
        float_alpha_at_step,
        tree_call_value,
        tree_put_value,
    ) = _map_flows_to_tree(
        fixed_cpn_times,
        fixed_cpn_flows,
        float_start_times,
        float_end_times,
        float_alphas,
        call_times,
        call_prices,
        put_times,
        put_prices,
        face,
        credit_spread,
        maturity_step,
        num_time_steps,
        dt,
        tree_times,
        df_times,
        df_values,
    )

    opt_values = np.zeros((num_time_steps, num_nodes))
    bond_values = np.zeros((num_time_steps, num_nodes))

    # Terminal payoff at maturity
    m = maturity_step
    vcall = tree_call_value[m]
    vput = tree_put_value[m]
    vhold = (1.0 + fixed_tree_flows[m]) * face
    vclean = vhold - accrued[m]
    value = min(max(vclean, vput), vcall) + accrued[m]

    for k in range(0, m + 1):
        bond_values[m, k] = vhold
        opt_values[m, k] = value

    # Backward induction from maturity to the valuation date
    for m in range(maturity_step - 1, -1, -1):
        flow = fixed_tree_flows[m] * face
        vcall = tree_call_value[m]
        vput = tree_put_value[m]

        n_end = float_end_at_step[m]
        has_float_reset = n_end > m
        if has_float_reset:
            p_rf = zcb_binomial_tree(m, n_end, r_t, dt)
            spread_df = np.exp(-credit_spread * (n_end - m) * dt)
            alpha_f = float_alpha_at_step[m]
        else:
            p_rf = np.zeros(1)
            spread_df = 1.0
            alpha_f = 0.0

        for k in range(0, m + 1):
            df = np.exp(-(r_t[m, k] + credit_spread) * dt)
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


def value_fixed_to_floating_tree(
    model: HWTree | BKTree | BDTTree,
    t_mat: float,
    df_times: np.ndarray,
    df_values: np.ndarray,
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
    face: float = 100.0,
    credit_spread: float = 0.0,
) -> tuple[float, float]:
    """Build the short-rate tree of model out to t_mat on the discount
    factors (df_times, df_values) and value a callable/puttable
    fixed-to-floating bond on it.

    The bond is valued on trees of model.num_time_steps and
    model.num_time_steps + 1 steps and the two results are averaged, which
    removes most of the odd-even oscillation of the tree price. The model is
    left with its original number of time steps.

    Returns (dirty_price_with_option, dirty_price_pure) in the units of face.
    """

    if isinstance(model, (HWTree, BKTree)):

        def _run_tree() -> tuple[float, float]:
            model.build_tree(t_mat, df_times, df_values)
            r_t = model.r_t if isinstance(model, HWTree) else model.rt
            return fixed_to_floating_trinomial_tree(
                fixed_cpn_times,
                fixed_cpn_flows,
                float_start_times,
                float_end_times,
                float_alphas,
                float_margin,
                call_times,
                call_prices,
                put_times,
                put_prices,
                face,
                credit_spread,
                t_mat,
                model.pu,
                model.pm,
                model.pd,
                r_t,
                model.dt,
                model.tree_times,
                model.df_times,
                model.dfs,
            )

    elif isinstance(model, BDTTree):

        def _run_tree() -> tuple[float, float]:
            model.build_tree(t_mat, df_times, df_values)
            return fixed_to_floating_binomial_tree(
                fixed_cpn_times,
                fixed_cpn_flows,
                float_start_times,
                float_end_times,
                float_alphas,
                float_margin,
                call_times,
                call_prices,
                put_times,
                put_prices,
                face,
                credit_spread,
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


########################################################################################
