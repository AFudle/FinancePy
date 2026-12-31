##############################################################################
# Copyright (C) 2018-2026 Dominic O'Kane
##############################################################################

from collections.abc import Sequence
from math import isfinite, isnan

import numpy as np

from ..market.curves.cds_curve import CDSCurve
from ..market.curves.discount_curve import DiscountCurve
from ..utils.check_values import check_curve_dt
from ..utils.date import Date
from ..utils.error import FinError
from ..utils.global_vars import G_DAYS_IN_YEAR
from ..utils.helpers import label_to_string

########################################################################################


def _validate_exposure_dates(value_dt: Date, exposure_dts: Sequence[Date]) -> list[Date]:
    if not isinstance(value_dt, Date):
        raise FinError("Valuation date must be a Date.")

    dts = list(exposure_dts)
    if not dts:
        raise FinError("Exposure dates cannot be empty.")

    for i, dt in enumerate(dts):
        if not isinstance(dt, Date):
            raise FinError("All exposure dates must be Date instances.")
        if dt <= value_dt:
            raise FinError("Exposure dates must be strictly after valuation date.")
        if i > 0 and dt <= dts[i - 1]:
            raise FinError("Exposure dates must be strictly increasing.")

    return dts


########################################################################################


def _check_curve(value_dt: Date, curve: DiscountCurve | CDSCurve) -> None:
    check_curve_dt(value_dt, curve)
    if value_dt != curve.anchor_dt:
        raise FinError("Valuation date must be the anchor date of the curves.")


########################################################################################


def _validate_exposure_vector(values: Sequence[float] | np.ndarray, n_dts: int, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1 or arr.shape[0] != n_dts:
        raise FinError(f"{name} must be a 1D sequence matching exposure_dts length.")
    if not np.all(np.isfinite(arr)):
        raise FinError(f"{name} must contain only finite values.")
    if np.any(arr < 0.0):
        raise FinError(f"{name} must be non-negative.")
    return arr


########################################################################################


class CollateralAgreement:
    """Credit Support Annex (CSA) collateral terms applied to netted MtM paths.

    Target collateral held from the counterparty at date t is

        C*(t) = max(V(t) - H_C, 0) - max(-V(t) - H_I, 0) + IA

    where H_C is the counterparty threshold, H_I is the own threshold, and IA
    is the independent amount held from the counterparty. When a positive
    minimum transfer amount (MTA) is specified, the posted collateral balance
    only moves when |C*(t) - C(t_prev)| >= MTA. See Gregory, *The xVA
    Challenge* (Ch. 6, 11).
    """

    def __init__(
        self,
        threshold: float = 0.0,
        own_threshold: float | None = None,
        min_transfer_amount: float = 0.0,
        independent_amount: float = 0.0,
    ) -> None:
        if isnan(threshold) or threshold < 0.0:
            raise FinError("Threshold must be non-negative.")

        own_h = threshold if own_threshold is None else own_threshold
        if isnan(own_h) or own_h < 0.0:
            raise FinError("Own threshold must be non-negative.")

        if not isfinite(min_transfer_amount) or min_transfer_amount < 0.0:
            raise FinError("Minimum transfer amount must be finite and non-negative.")

        if not isfinite(independent_amount):
            raise FinError("Independent amount must be finite.")

        self.threshold = float(threshold)
        self.own_threshold = float(own_h)
        self.min_transfer_amount = float(min_transfer_amount)
        self.independent_amount = float(independent_amount)

    def apply(self, mtm_paths: np.ndarray) -> np.ndarray:
        """Return post-collateral MtM paths V(t) - C(t) of shape (n_paths, n_dates)."""

        mtm = np.asarray(mtm_paths, dtype=float)
        if mtm.ndim != 2:
            raise FinError("mtm_paths must be a 2D array of shape (num_paths, num_dates).")

        target = (
            np.maximum(mtm - self.threshold, 0.0)
            - np.maximum(-mtm - self.own_threshold, 0.0)
            + self.independent_amount
        )

        if self.min_transfer_amount == 0.0:
            return mtm - target

        collateral = np.empty_like(target)
        prev = np.full(mtm.shape[0], self.independent_amount, dtype=float)
        for j in range(mtm.shape[1]):
            call = target[:, j]
            move = np.abs(call - prev) >= self.min_transfer_amount
            prev = np.where(move, call, prev)
            collateral[:, j] = prev

        return mtm - collateral

    def __repr__(self) -> str:
        s = label_to_string("OBJECT TYPE", type(self).__name__)
        s += label_to_string("THRESHOLD", self.threshold)
        s += label_to_string("OWN THRESHOLD", self.own_threshold)
        s += label_to_string("MIN TRANSFER AMOUNT", self.min_transfer_amount)
        s += label_to_string("INDEPENDENT AMOUNT", self.independent_amount)
        return s


########################################################################################


class ExposureProfile:
    """Pathwise counterparty exposure profile for a single trade or portfolio.

    Accepts either one 2D MtM array of shape ``(num_paths, num_dates)`` or a
    sequence of per-trade 2D arrays of identical shape. Under ``netting=True``,
    trade values are summed pathwise before flooring at zero and applying any
    ``CollateralAgreement``. Under ``netting=False``, positive and negative
    exposures are floored per trade and then summed.
    """

    def __init__(
        self,
        value_dt: Date,
        exposure_dts: Sequence[Date],
        mtm_paths: np.ndarray | Sequence[np.ndarray],
        netting: bool = True,
        collateral: CollateralAgreement | None = None,
    ) -> None:
        self.value_dt = value_dt
        self.exposure_dts = _validate_exposure_dates(value_dt, exposure_dts)
        self.netting = bool(netting)
        self.collateral = collateral

        if not self.netting and collateral is not None:
            raise FinError("Collateral agreement requires netting=True.")

        trades = self._normalize_mtm_paths(mtm_paths, len(self.exposure_dts))

        if self.netting:
            net_mtm = np.sum(trades, axis=0)
            if collateral is not None:
                net_mtm = collateral.apply(net_mtm)
            self.positive_exposures = np.maximum(net_mtm, 0.0)
            self.negative_exposures = np.maximum(-net_mtm, 0.0)
        else:
            self.positive_exposures = np.sum([np.maximum(t, 0.0) for t in trades], axis=0)
            self.negative_exposures = np.sum([np.maximum(-t, 0.0) for t in trades], axis=0)

        self.ee = np.mean(self.positive_exposures, axis=0)
        self.ene = np.mean(self.negative_exposures, axis=0)

    @staticmethod
    def _normalize_mtm_paths(
        mtm_paths: np.ndarray | Sequence[np.ndarray], n_dts: int
    ) -> list[np.ndarray]:
        if isinstance(mtm_paths, np.ndarray):
            raw_list = [mtm_paths]
        else:
            raw_list = list(mtm_paths)
            if not raw_list:
                raise FinError("mtm_paths cannot be empty.")

        trades: list[np.ndarray] = []
        expected_shape = None
        for arr_in in raw_list:
            arr = np.asarray(arr_in, dtype=float)
            if arr.ndim != 2:
                raise FinError("Each MtM path array must be 2D (num_paths, num_dates).")
            if arr.shape[0] < 1:
                raise FinError("MtM path array must have at least one path.")
            if arr.shape[1] != n_dts:
                raise FinError("MtM path array columns must match exposure_dts length.")
            if not np.all(np.isfinite(arr)):
                raise FinError("MtM path array must contain only finite values.")
            if expected_shape is None:
                expected_shape = arr.shape
            elif arr.shape != expected_shape:
                raise FinError("All trade MtM path arrays must have the same shape.")
            trades.append(arr)

        return trades

    def pfe(self, quantile: float = 0.95) -> np.ndarray:
        """Potential Future Exposure at the given confidence level in (0, 1)."""

        if not isfinite(quantile) or not 0.0 < quantile < 1.0:
            raise FinError("Quantile must lie strictly in (0.0, 1.0).")
        return np.quantile(self.positive_exposures, quantile, axis=0)

    def effective_ee(self) -> np.ndarray:
        """Non-decreasing Effective Expected Exposure (Basel III)."""

        return np.maximum.accumulate(self.ee)

    def _time_average(self, values: np.ndarray, horizon_dt: Date | None) -> float:
        if horizon_dt is None:
            active_dts = self.exposure_dts
        else:
            if not isinstance(horizon_dt, Date):
                raise FinError("horizon_dt must be a Date.")
            active_dts = [dt for dt in self.exposure_dts if dt <= horizon_dt]
            if not active_dts:
                raise FinError("No exposure dates on or before horizon_dt.")

        times = np.array([0.0] + [(dt - self.value_dt) / G_DAYS_IN_YEAR for dt in active_dts])
        dt_weights = np.diff(times)
        return float(np.dot(values[: len(active_dts)], dt_weights) / times[-1])

    def epe(self, horizon_dt: Date | None = None) -> float:
        """Time-weighted Expected Positive Exposure up to horizon_dt."""

        return self._time_average(self.ee, horizon_dt)

    def eepe(self, horizon_dt: Date | None = None) -> float:
        """Time-weighted Effective Expected Positive Exposure up to horizon_dt."""

        return self._time_average(self.effective_ee(), horizon_dt)

    def __repr__(self) -> str:
        s = label_to_string("OBJECT TYPE", type(self).__name__)
        s += label_to_string("VALUE DATE", str(self.value_dt))
        s += label_to_string("NUM PATHS", self.positive_exposures.shape[0])
        s += label_to_string("NUM DATES", len(self.exposure_dts))
        s += label_to_string("NETTING", str(self.netting))
        s += label_to_string("COLLATERALIZED", str(self.collateral is not None))
        return s


########################################################################################


class CounterpartyValuationAdjustment:
    """Product-agnostic Counterparty Valuation Adjustment (CVA / DVA / BCVA) engine.

    Integrates expected positive and negative exposures against counterparty
    and own survival curves under the assumption of independence between market
    exposures and default times (no wrong-way risk). Defaults within period
    (t_{i-1}, t_i] are recognised at t_i:

        CVA = (1 - R_C) * sum_i (Q_C(t_{i-1}) - Q_C(t_i)) * D(0, t_i) * EE(t_i)
        DVA = (1 - R_I) * sum_i (Q_I(t_{i-1}) - Q_I(t_i)) * D(0, t_i) * ENE(t_i)

    For bilateral CVA (Brigo & Capponi 2009; Gregory), each party's default
    term is weighted by the other party's survival probability to t_i
    (first-to-default), and BCVA = CVA_bilateral - DVA_bilateral.
    """

    def __init__(
        self,
        recovery_rate: float,
        own_recovery_rate: float | None = None,
    ) -> None:
        if isnan(recovery_rate) or not 0.0 <= recovery_rate <= 1.0:
            raise FinError("Recovery rate must lie in [0.0, 1.0].")

        if own_recovery_rate is not None:
            if isnan(own_recovery_rate) or not 0.0 <= own_recovery_rate <= 1.0:
                raise FinError("Own recovery rate must lie in [0.0, 1.0].")

        self.recovery_rate = float(recovery_rate)
        self.own_recovery_rate = None if own_recovery_rate is None else float(own_recovery_rate)

    def _integrate(
        self,
        value_dt: Date,
        dts: list[Date],
        exposures: np.ndarray,
        recovery_rate: float,
        discount_curve: DiscountCurve,
        default_curve: CDSCurve | DiscountCurve,
        other_curve: CDSCurve | DiscountCurve | None,
        discounted: bool,
    ) -> float:
        prev_q = default_curve.survival_prob(value_dt)
        expected_loss = 0.0

        for dt, exp_val in zip(dts, exposures):
            q = default_curve.survival_prob(dt)
            pd = prev_q - q
            prev_q = q
            df = 1.0 if discounted else discount_curve.df(dt)
            surv_other = 1.0 if other_curve is None else other_curve.survival_prob(dt)
            expected_loss += surv_other * pd * df * float(exp_val)

        return float((1.0 - recovery_rate) * expected_loss)

    def cva(
        self,
        value_dt: Date,
        exposure_dts: Sequence[Date],
        expected_exposures: Sequence[float] | np.ndarray,
        discount_curve: DiscountCurve,
        survival_curve: CDSCurve | DiscountCurve,
        discounted: bool = False,
    ) -> float:
        """Compute unilateral CVA as a positive cost to the holder."""

        dts = _validate_exposure_dates(value_dt, exposure_dts)
        ee = _validate_exposure_vector(expected_exposures, len(dts), "expected_exposures")
        if not discounted:
            _check_curve(value_dt, discount_curve)
        _check_curve(value_dt, survival_curve)

        return self._integrate(
            value_dt, dts, ee, self.recovery_rate, discount_curve, survival_curve, None, discounted
        )

    def dva(
        self,
        value_dt: Date,
        exposure_dts: Sequence[Date],
        expected_neg_exposures: Sequence[float] | np.ndarray,
        discount_curve: DiscountCurve,
        own_survival_curve: CDSCurve | DiscountCurve,
        discounted: bool = False,
    ) -> float:
        """Compute unilateral DVA as a positive benefit to the holder."""

        if self.own_recovery_rate is None:
            raise FinError("Own recovery rate must be set to compute DVA.")

        dts = _validate_exposure_dates(value_dt, exposure_dts)
        ene = _validate_exposure_vector(
            expected_neg_exposures, len(dts), "expected_neg_exposures"
        )
        if not discounted:
            _check_curve(value_dt, discount_curve)
        _check_curve(value_dt, own_survival_curve)

        return self._integrate(
            value_dt,
            dts,
            ene,
            self.own_recovery_rate,
            discount_curve,
            own_survival_curve,
            None,
            discounted,
        )

    def bilateral_cva(
        self,
        value_dt: Date,
        exposure_dts: Sequence[Date],
        expected_exposures: Sequence[float] | np.ndarray,
        expected_neg_exposures: Sequence[float] | np.ndarray,
        discount_curve: DiscountCurve,
        survival_curve: CDSCurve | DiscountCurve,
        own_survival_curve: CDSCurve | DiscountCurve,
        discounted: bool = False,
    ) -> dict[str, float]:
        """Compute first-to-default bilateral CVA, DVA, and net BCVA = CVA - DVA."""

        if self.own_recovery_rate is None:
            raise FinError("Own recovery rate must be set to compute bilateral CVA.")

        dts = _validate_exposure_dates(value_dt, exposure_dts)
        ee = _validate_exposure_vector(expected_exposures, len(dts), "expected_exposures")
        ene = _validate_exposure_vector(
            expected_neg_exposures, len(dts), "expected_neg_exposures"
        )
        if not discounted:
            _check_curve(value_dt, discount_curve)
        _check_curve(value_dt, survival_curve)
        _check_curve(value_dt, own_survival_curve)

        cva_val = self._integrate(
            value_dt,
            dts,
            ee,
            self.recovery_rate,
            discount_curve,
            survival_curve,
            own_survival_curve,
            discounted,
        )
        dva_val = self._integrate(
            value_dt,
            dts,
            ene,
            self.own_recovery_rate,
            discount_curve,
            own_survival_curve,
            survival_curve,
            discounted,
        )
        return {"cva": cva_val, "dva": dva_val, "bcva": cva_val - dva_val}

    def value_profile(
        self,
        profile: ExposureProfile,
        discount_curve: DiscountCurve,
        survival_curve: CDSCurve | DiscountCurve,
        own_survival_curve: CDSCurve | DiscountCurve | None = None,
    ) -> dict[str, float]:
        """Value unilateral or bilateral CVA directly from an ExposureProfile."""

        if not isinstance(profile, ExposureProfile):
            raise FinError("profile must be an ExposureProfile instance.")

        if own_survival_curve is None:
            cva_val = self.cva(
                profile.value_dt,
                profile.exposure_dts,
                profile.ee,
                discount_curve,
                survival_curve,
            )
            return {"cva": cva_val}

        return self.bilateral_cva(
            profile.value_dt,
            profile.exposure_dts,
            profile.ee,
            profile.ene,
            discount_curve,
            survival_curve,
            own_survival_curve,
        )

    def __repr__(self) -> str:
        s = label_to_string("OBJECT TYPE", type(self).__name__)
        s += label_to_string("RECOVERY RATE", self.recovery_rate)
        own_r = "None" if self.own_recovery_rate is None else self.own_recovery_rate
        s += label_to_string("OWN RECOVERY RATE", own_r)
        return s


########################################################################################
