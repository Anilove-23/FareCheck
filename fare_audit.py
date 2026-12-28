"""Receipt review for Anilove-23/FareCheck. Miles, seconds and USD."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import TimeSeriesSplit

REQUIRED = ["pickup", "dropoff", "passengers", "distance", "tolls",
            "pickup_borough", "dropoff_borough"]
BANDS = ["0–2 mi", "2–5 mi", "Over 5 mi"]
CLOCK = ["year", "month", "day", "hour", "minute", "second"]


def distance_band(miles):
    return pd.cut(miles, [0, 2, 5, np.inf], labels=BANDS)


def prepare_trips(receipts, feature_names):
    """Convert raw taxi rows to the exact column order the fitted pipeline expects."""
    missing = sorted(set(REQUIRED) - set(receipts.columns))
    if missing:
        raise ValueError("Missing input columns: " + ", ".join(missing))
    rows = receipts[REQUIRED].reset_index(drop=True)
    X = pd.DataFrame(index=rows.index)
    reason = pd.Series("", index=rows.index, dtype=object)

    def flag(mask, message):
        # Report the first failure for each row so one bad receipt cannot stop a batch.
        reason.loc[reason.eq("") & mask] = message

    for name in ["distance", "passengers", "tolls"]:
        X[name] = pd.to_numeric(rows[name], errors="coerce").astype(float)
        flag(~np.isfinite(X[name]), "Missing or invalid " + name)
    flag(X.distance <= 0, "Distance must be positive")
    flag((X.passengers < 1) | (X.passengers % 1 != 0), "Verify passenger count")
    flag(X.tolls < 0, "Verify toll amount")

    times = {}
    for end in ["pickup", "dropoff"]:
        time = pd.to_datetime(rows[end], format="mixed", errors="coerce")
        if not pd.api.types.is_datetime64_any_dtype(time) or time.dt.tz is not None:
            raise ValueError("Use timezone-free NYC local timestamps for this model.")
        times[end] = time
        flag(time.isna(), "Invalid " + end + " timestamp")
        for field in CLOCK:
            X[end + "_" + field] = getattr(time.dt, field)
        prefix = end + "_borough_"
        names = [n for n in feature_names if n.startswith(prefix)]
        borough = rows[end + "_borough"].astype("string").str.strip()
        known = [n[len(prefix):] for n in names]
        flag(~borough.isin(known), "Missing or unseen " + end + " borough")
        for name, level in zip(names, known):
            X[name] = borough.eq(level).fillna(False).astype(float)
    X["duration"] = (times["dropoff"] - times["pickup"]).dt.total_seconds()
    flag(X.duration <= 0, "Dropoff must follow pickup")
    unsupported = sorted(set(feature_names) - set(X.columns))
    if unsupported:
        raise ValueError("Unexpected model inputs: " + ", ".join(unsupported))
    return X[list(feature_names)], reason


def _limits(X):
    return X[["distance", "duration", "passengers", "tolls"]].agg(["min", "max"])


def _outside(X, limits):
    return (X[limits.columns].lt(limits.loc["min"]) |
            X[limits.columns].gt(limits.loc["max"])).any(axis=1)


def classify(gap, review, high):
    """Only the positive side matters when looking for unusually high charges."""
    return np.select([gap > high, gap > review],
                     ["High priority", "Review"], default="Normal")


@dataclass
class FareAudit:
    model: object
    thresholds: pd.DataFrame
    limits: pd.DataFrame

    @classmethod
    def calibrate(cls, best_model, X_train, y_train, n_splits=5):
        """Learn gates on earlier rides. The supplied fitted model stays unchanged."""
        names = list(best_model.feature_names_in_)
        if set(names) & {"fare", "total", "tip"}:
            raise ValueError("Remove billing leakage before auditing.")
        if "duration" not in names or "distance" not in names:
            raise ValueError("Expected the FareCheck distance and duration features.")
        if isinstance(y_train, pd.Series) and not X_train.index.equals(y_train.index):
            raise ValueError("X_train and y_train indexes do not match.")
        X = X_train[names].reset_index(drop=True)
        y = np.asarray(y_train, dtype=float)
        if y.shape != (len(X),) or not np.isfinite(y).all():
            raise ValueError("Expected one finite training fare per row.")
        dates = pd.to_datetime({f: X["dropoff_" + f] for f in CLOCK})
        if not dates.is_monotonic_increasing:
            raise ValueError("Sort X_train and y_train together by dropoff time first.")

        # Each validation ride is predicted by a clone fitted only on earlier rides.
        errors = pd.Series(np.nan, index=X.index)
        for fit, val in TimeSeriesSplit(n_splits=n_splits).split(X):
            earlier, later = X.iloc[fit], X.iloc[val]
            fold = clone(best_model).fit(earlier, y[fit])
            valid = (~_outside(later, _limits(earlier)) & later.distance.gt(0)
                     & later.duration.gt(0) & later.passengers.gt(0))
            eligible = later.loc[valid]
            if eligible.empty:
                continue
            pred = fold.predict(eligible)
            positive = np.isfinite(pred) & (pred > 0)
            idx = eligible.index[positive]
            errors.loc[idx] = y[idx] - pred[positive]

        # A $3 miss can be much more unusual on a short ride than a long one.
        groups = errors.groupby(distance_band(X.distance), observed=False)
        thresholds = pd.DataFrame({"rides": groups.count(),
                                   "review_usd": groups.quantile(.95).clip(lower=0),
                                   "high_usd": groups.quantile(.99).clip(lower=0)})
        if (thresholds.rides < 100).any():
            raise ValueError("Need at least 100 valid residuals per band. Use more training data.")
        return cls(best_model, thresholds, _limits(X))

    def audit(self, receipts):
        """Accept a single dictionary or a batch of raw FareCheck CSV rows."""
        if isinstance(receipts, dict):
            receipts = pd.DataFrame([receipts])
        rows = receipts.reset_index(drop=True)
        if "fare" not in rows:
            raise ValueError("The receipt needs a base fare column named 'fare'.")
        X, reason = prepare_trips(rows, self.model.feature_names_in_)
        fare = pd.to_numeric(rows.fare, errors="coerce").astype(float)
        reason.loc[reason.eq("") & (~np.isfinite(fare) | (fare < 0))] = "Invalid base fare"
        status = pd.Series("Check data", index=X.index, dtype=object)
        for name in self.limits.columns:
            lo, hi = self.limits[name]
            bad = reason.eq("") & ~X[name].between(lo, hi)
            reason.loc[bad] = f"{name} outside training range [{lo:g}, {hi:g}]"
            status.loc[bad] = "Outside range"

        # Do not guess fares for invalid rides or unsupported extrapolations.
        eligible = reason.eq("")
        expected = pd.Series(np.nan, index=X.index)
        if eligible.any():
            expected.loc[eligible] = self.model.predict(X.loc[eligible])
        bad_pred = eligible & (~np.isfinite(expected) | (expected <= 0))
        reason.loc[bad_pred] = "Model returned an unusable estimate"
        status.loc[bad_pred] = "Outside range"
        expected.loc[bad_pred] = np.nan

        band = distance_band(X.distance)
        low = band.map(self.thresholds.review_usd).astype(float)
        high = band.map(self.thresholds.high_usd).astype(float)
        gap = fare - expected
        scored = expected.notna()
        status.loc[scored] = classify(gap[scored], low[scored], high[scored])
        for label, message in [
            ("Normal", "Within the upper review threshold"),
            ("Review", "Exceeds the 95th percentile for this distance band"),
            ("High priority", "Exceeds the 99th percentile for this distance band"),
        ]:
            reason.loc[status.eq(label)] = message
        return pd.DataFrame({
            "row_id": np.arange(1, len(rows) + 1),
            "receipt_id": rows.get("receipt_id", pd.Series(np.arange(1, len(rows)+1))),
            "distance_mi": X.distance, "duration_sec": X.duration,
            "fare": fare, "expected_fare": expected, "gap_usd": gap,
            "deviation_pct": 100 * gap / expected, "distance_band": band,
            "review_above_usd": low.where(scored), "high_above_usd": high.where(scored),
            "status": status, "reason": reason,
        })

    @staticmethod
    def review_queue(report, budget=None):
        """Rank flagged rides by tier, then excess dollars. Default cap is floor(1%)."""
        if budget is None:
            budget = len(report) // 100
        if not isinstance(budget, (int, np.integer)) or budget < 0:
            raise ValueError("budget must be a nonnegative integer")
        flagged = report.loc[report.status.isin(["High priority", "Review"])].copy()
        flagged["_tier"] = flagged.status.eq("High priority")
        ranked = flagged.sort_values(["_tier", "gap_usd", "row_id"],
                                     ascending=[False, False, True]).head(budget)
        ranked = ranked.drop(columns="_tier").reset_index(drop=True)
        ranked.insert(0, "rank", np.arange(1, len(ranked) + 1))
        return ranked
