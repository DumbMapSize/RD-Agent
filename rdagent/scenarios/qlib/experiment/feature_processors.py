import numpy as np
import pandas as pd
from qlib.contrib.data.handler import Alpha158
from qlib.contrib.data.loader import Alpha158DL
from qlib.data import D
from qlib.data.dataset.processor import Processor, get_group_columns


ALPHA158_CORE_CONFIG = {
    "kbar": {},
    "rolling": {
        "windows": [5, 10, 20, 30, 60],
        "include": ["ROC", "MA", "STD", "BETA", "RSQR", "RESI", "MAX", "MIN", "QTLU", "QTLD"],
    },
}

DEFAULT_LIQUIDITY_EXPRESSION = "Log(Mean($close * $volume + 1e-6, 20) + 1e-6)"


class Alpha158CoreDL(Alpha158DL):
    """Load the Core_PriceVol subset of Alpha158."""

    @staticmethod
    def get_feature_config(config=ALPHA158_CORE_CONFIG):
        rolling = config.get("rolling", {})
        # QLib's rolling selector is named LOW, while the emitted feature is MIN.
        include = rolling.get("include")
        if include is not None and "MIN" in include:
            selectors = ["LOW" if name == "MIN" else name for name in include]
            config = {**config, "rolling": {**rolling, "include": selectors}}
        return Alpha158DL.get_feature_config(config)


class Alpha158Core(Alpha158):
    """Use Core_PriceVol with the standard Alpha158 handler processors."""

    def get_feature_config(self):
        return Alpha158CoreDL.get_feature_config()


class Float64Features(Processor):
    """Keep feature preprocessing precision independent of appended factor dtypes."""

    def __call__(self, df):
        columns = get_group_columns(df, "feature")
        df[columns] = df[columns].astype("float64", copy=False)
        return df


def _winsorize(values: np.ndarray, mad_clip: float) -> np.ndarray:
    median = np.median(values)
    mad = 1.4826 * np.median(np.abs(values - median))
    if mad <= 1e-12:
        return values
    limit = mad_clip * mad
    return np.clip(values, median - limit, median + limit)


def _winsorized_zscore(values: np.ndarray, mad_clip: float, z_clip: float) -> np.ndarray:
    winsorized = _winsorize(values, mad_clip)
    # Center relative to an observed value first so constant inputs stay exactly zero.
    centered = winsorized - winsorized[0]
    centered -= centered.mean()
    scale = np.sqrt(np.mean(centered**2))
    if scale == 0:
        return np.zeros_like(values)
    return np.clip(centered / scale, -z_clip, z_clip)


def _load_risk_expressions(index: pd.MultiIndex, expressions: list[str]) -> pd.DataFrame:
    if expressions and len(index):
        dates = index.get_level_values("datetime")
        instruments = index.get_level_values("instrument").unique().tolist()
        fetched = D.features(instruments, expressions, start_time=dates.min(), end_time=dates.max())
        if not fetched.empty:
            if fetched.index.names != index.names:
                fetched = fetched.reorder_levels(index.names)
            return fetched.reindex(index)
    return pd.DataFrame(np.nan, index=index, columns=expressions)


class CSRiskNeutralizeLabel(Processor):
    """Residualize and normalize learning labels within each trading date."""

    def __init__(
        self,
        fields_group: str = "label",
        risk_features: tuple[str, ...] | list[str] = ("STD60", "STD20", "BETA60"),
        liquidity_expr: str | None = DEFAULT_LIQUIDITY_EXPRESSION,
        risk_clip: float = 3.0,
        ols_label_clip: float = 5.0,
        clip_std: float = 3.0,
        min_cross_section: int = 15,
        risk_exprs: dict[str, str] | None = None,
    ) -> None:
        super().__init__()
        self.fields_group = fields_group
        self.risk_features = tuple(risk_features)
        self.risk_exprs = dict(risk_exprs or {})
        self.liquidity_expr = liquidity_expr
        self.risk_clip = risk_clip
        self.ols_label_clip = ols_label_clip
        self.clip_std = clip_std
        self.min_cross_section = min_cross_section

    def is_for_infer(self) -> bool:
        return False

    def readonly(self) -> bool:
        return True

    def _risk_values(self, df: pd.DataFrame) -> np.ndarray:
        missing = [name for name in self.risk_features if ("feature", name) not in df.columns]
        missing_exprs = {}
        if missing:
            expressions, names = Alpha158DL.get_feature_config()
            by_name = dict(zip(names, expressions, strict=True))
            by_name.update(getattr(self, "risk_exprs", {}))
            for name in missing:
                if name not in by_name:
                    raise ValueError(f"No QLib expression for risk feature {name!r}; supply it in risk_exprs")
                missing_exprs[name] = by_name[name]

        expressions = list(missing_exprs.values())
        if self.liquidity_expr is not None:
            expressions.append(self.liquidity_expr)
        liquidity = getattr(self, "_fold_liquidity", None)
        if liquidity is not None and expressions == [DEFAULT_LIQUIDITY_EXPRESSION] and not missing:
            fetched = liquidity.reindex(df.index).to_frame()
        else:
            fetched = _load_risk_expressions(df.index, list(dict.fromkeys(expressions)))

        exposures = [
            fetched[missing_exprs[name]] if name in missing_exprs else df[("feature", name)]
            for name in self.risk_features
        ]
        if self.liquidity_expr is not None:
            exposures.append(fetched[self.liquidity_expr])
        if not exposures:
            return np.empty((len(df), 0))
        return np.column_stack([series.to_numpy(dtype=float, na_value=np.nan) for series in exposures])

    def _normalize(self, y: np.ndarray, risks: np.ndarray) -> np.ndarray:
        if len(y) < self.min_cross_section or risks.shape[1] == 0:
            return _winsorized_zscore(y, self.clip_std, self.clip_std)

        design = np.zeros((len(y), risks.shape[1] + 1))
        design[:, 0] = 1.0
        for column, values in enumerate(risks.T, start=1):
            finite = np.isfinite(values)
            if finite.any():
                design[finite, column] = _winsorized_zscore(values[finite], 3.0, self.risk_clip)

        beta = np.linalg.lstsq(design, _winsorize(y, self.ols_label_clip), rcond=None)[0]
        residual = y - design[:, 1:] @ beta[1:]
        # Avoid amplifying floating-point noise when the exposures explain the entire cross-section.
        tolerance = np.finfo(float).eps * len(y) * np.max(np.abs(y))
        if np.ptp(residual) <= tolerance:
            return np.zeros_like(y)
        return _winsorized_zscore(residual, self.clip_std, self.clip_std)

    def __call__(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df

        columns = get_group_columns(df, self.fields_group)
        labels = df[columns].to_numpy(dtype=float, na_value=np.nan)
        risk_values = self._risk_values(df)
        normalized = np.full_like(labels, np.nan)
        for rows in df.groupby(level="datetime", sort=False).indices.values():
            for column in range(labels.shape[1]):
                finite_rows = rows[np.isfinite(labels[rows, column])]
                if len(finite_rows) >= 2:
                    normalized[finite_rows, column] = self._normalize(labels[finite_rows, column], risk_values[finite_rows])

        # Replace only the label columns and let the unchanged feature blocks be shared.
        result = df.copy(deep=False)
        result[columns] = normalized
        return result
