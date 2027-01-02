"""Generate the full and debug QLib factor input bundles."""
import fcntl
import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path

import pandas as pd
import qlib
from qlib.data import D

PV = ["$open", "$close", "$high", "$low", "$volume", "$factor"]
BASIC = ["$amount", "$turn", "$float_mv", "$pe_ttm", "$pb_mrq", "$ps_ttm", "$pcf_ncf_ttm", "$is_st", "$listed_days"]
INDUSTRY = {"industry_code": "object", "industry_name": "object", "industry_id": "float64",
            "industry_update_date": "datetime64[ns]"}
MARGIN = ["$rz_balance", "$rz_buy", "$rz_repay", "$rz_net_buy", "$rq_volume", "$rq_balance",
          "$rq_sell", "$rq_repay", "$rzrq_balance"]
MARGIN_LAG = 1
MONEYFLOW = [
    "$mf_buy_sm", "$mf_sell_sm", "$mf_buy_md", "$mf_sell_md",
    "$mf_buy_lg", "$mf_sell_lg", "$mf_buy_elg", "$mf_sell_elg", "$mf_net_active",
]
FUNDAMENTAL = [
    "$roe_ttm", "$q_roe", "$q_gross_margin", "$ocf_to_rev_ttm", "$accrual_ratio",
    "$q_profit_yoy", "$q_sales_yoy", "$debt_to_assets",
    "$pre_report_ep", "$forecast_yoy_mid", "$forecast_yoy_spread", "$forecast_type",
    "$days_since_report",
]
DEBUG_START = "2015-01-01"
DEBUG_END = "2021-12-31"
PANELS = {"daily_basic": BASIC, "daily_industry": list(INDUSTRY)}
OPTIONAL_PANELS = {
    "margin": ("daily_margin", MARGIN),
    "moneyflow": ("daily_moneyflow", MONEYFLOW),
    "fundamental": ("daily_fundamental", FUNDAMENTAL),
}


def provider_dir():
    return Path(os.environ.get("QLIB_DATA_DIR", "~/.qlib/qlib_data/cn_data")).expanduser().resolve()


@contextmanager
def snapshot(root):
    handle = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(handle, fcntl.LOCK_SH)
        yield {
            "tier1": _metadata(root),
            "margin": _optional_metadata(root, "margin", require_audit_sha=True),
            "moneyflow": _optional_metadata(root, "moneyflow"),
            "fundamental": _optional_metadata(root, "fundamental"),
        }
    finally:
        os.close(handle)


def _metadata(root):
    paths = [root / f"metadata/tier1_{name}.json" for name in ("schema", "audit")]
    paths.extend(root / f"panels/{name}.parquet" for name in PANELS)
    if not any(os.path.lexists(p) for p in [*paths, root / "metadata/industry_vocab.json",
                                            root / "metadata/tier1_stock_basic.parquet"]):
        return None
    if not all(p.is_file() for p in paths):
        raise ValueError("Incomplete Tier 1 store")
    schema, audit = (json.loads(path.read_text()) for path in paths[:2])
    if any(doc.get("schema_version") != 2 for doc in (schema, audit)):
        raise ValueError("Expected Tier 1 schema_version 2")
    if not schema.get("generation") or schema["generation"] != audit.get("generation"):
        raise ValueError("Tier 1 generation mismatch")
    if audit.get("status") not in ("passed", "review") or schema.get("scope") != audit.get("scope"):
        raise ValueError("Invalid Tier 1 audit status or scope")
    rows = audit.get("rows")
    if not isinstance(rows, int) or schema.get("rows", rows) != rows:
        raise ValueError("Invalid Tier 1 row count")
    if audit["status"] == "review":
        print(f"Tier 1 generation {schema['generation']} has audit status review")
    return schema, audit


def _optional_metadata(root, name, *, require_audit_sha=False):
    panel_name = OPTIONAL_PANELS[name][0]
    paths = [root / f"metadata/{name}_schema.json", root / f"metadata/{name}_audit.json",
             root / f"panels/{panel_name}.parquet"]
    if not any(os.path.lexists(p) for p in paths):
        return None
    if not all(p.is_file() for p in paths):
        raise ValueError(f"Incomplete {name} store")
    schema, audit = (json.loads(path.read_text()) for path in paths[:2])
    if any(doc.get("schema_version") != 1 for doc in (schema, audit)) or audit.get("status") != "passed":
        raise ValueError(f"Invalid {name} schema or audit")
    if not schema.get("generation") or schema["generation"] != audit.get("generation"):
        raise ValueError(f"{name} generation mismatch")
    if type(schema.get("rows")) is not int or schema["rows"] != audit.get("rows"):
        raise ValueError(f"{name} row count mismatch")
    if not schema.get("sha256"):
        raise ValueError(f"Missing {name} checksum")
    if require_audit_sha:
        if schema["sha256"] != audit.get("sha256"):
            raise ValueError(f"{name} checksum mismatch")
    elif "sha256" in audit and schema["sha256"] != audit["sha256"]:
        raise ValueError(f"{name} checksum mismatch")
    return schema


def _margin_metadata(root):
    return _optional_metadata(root, "margin", require_audit_sha=True)


def lag_margin(frame, root, target):
    calendar = pd.DatetimeIndex((root / "calendars/day.txt").read_text().splitlines())
    if calendar.empty or not calendar.is_monotonic_increasing or not calendar.is_unique:
        raise ValueError("Invalid QLib calendar")
    frame.index = frame.index.remove_unused_levels()
    positions = calendar.get_indexer(frame.index.levels[0])
    if (positions < 0).any():
        raise ValueError("Margin date outside QLib calendar")
    # Move date levels, never carry a stock's last observation across gaps.
    valid = positions + MARGIN_LAG < len(calendar)
    shifted = frame.loc[valid[frame.index.codes[0]]]
    shifted.index = shifted.index.remove_unused_levels().set_levels(
        calendar.take(positions[valid] + MARGIN_LAG), level=0)
    return shifted.reindex(target)


def equities(index):
    if list(index.names) != ["datetime", "instrument"] or not index.is_unique or not index.is_monotonic_increasing:
        raise ValueError("Expected sorted unique daily_pv (datetime, instrument)")
    return index[~index.levels[1].str.startswith(("SH000", "SZ399"))[index.codes[1]]]


def select_debug_index(index):
    """Select the full-cross-section pre-OOS debug window from a sorted PV MultiIndex."""
    if list(index.names) != ["datetime", "instrument"] or not index.is_unique or not index.is_monotonic_increasing:
        raise ValueError("Expected sorted unique daily_pv (datetime, instrument)")
    start, stop = index.slice_locs(pd.Timestamp(DEBUG_START), pd.Timestamp(DEBUG_END))
    return index[start:stop].remove_unused_levels()


def write(
    frame,
    path,
    generation,
    margin_generation=None,
    moneyflow_generation=None,
    fundamental_generation=None,
):
    with pd.HDFStore(path, mode="w") as store:
        store.put("data", frame, format="fixed")
        attrs = store.get_storer("data").attrs
        attrs.tier1_generation = generation
        attrs.margin_generation = margin_generation
        attrs.margin_disclosure_lag = MARGIN_LAG if margin_generation else None
        attrs.moneyflow_generation = moneyflow_generation
        attrs.fundamental_generation = fundamental_generation
        attrs.qlib_provider = str(provider_dir())


def _common_panel_end(snaps):
    ends = []
    if snaps["tier1"]:
        end = snaps["tier1"][0].get("scope", {}).get("end")
        if end:
            ends.append(str(end))
    for key in OPTIONAL_PANELS:
        schema = snaps[key]
        if schema:
            end = schema.get("scope", {}).get("end")
            if end:
                ends.append(str(end))
    return min(ends) if ends else None


def generate(output_dir=None):
    root = provider_dir()
    out = Path(output_dir or os.environ.get("QLIB_OUTPUT_DIR", "."))
    out.mkdir(parents=True, exist_ok=True)
    qlib.init(provider_uri=str(root))
    instruments = D.instruments()
    full = D.features(instruments, PV, freq="day").swaplevel().sort_index().loc["2008-12-29":].sort_index()
    with snapshot(root) as snaps:
        common_end = _common_panel_end(snaps)
        if common_end is not None:
            full = full.loc[:common_end].copy()
            full.index = full.index.remove_unused_levels()
        start, stop = full.index.slice_locs(pd.Timestamp(DEBUG_START), pd.Timestamp(DEBUG_END))
        debug = full.iloc[start:stop].copy()
        debug.index = debug.index.remove_unused_levels()
        tier = snaps["tier1"]
        margin = snaps["margin"]
        moneyflow = snaps["moneyflow"]
        fundamental = snaps["fundamental"]
        generations = (
            tier[0]["generation"] if tier else None,
            margin["generation"] if margin else None,
            moneyflow["generation"] if moneyflow else None,
            fundamental["generation"] if fundamental else None,
        )
        write(full, out / "daily_pv_all.h5", *generations)
        write(debug, out / "daily_pv_debug.h5", *generations)
        panels = PANELS.copy() if tier else {}
        optional_by_panel = {}
        for key, (panel_name, cols) in OPTIONAL_PANELS.items():
            if snaps[key]:
                panels[panel_name] = cols
                optional_by_panel[panel_name] = (key, snaps[key])
        if not panels:
            return
        full_index, debug_index = equities(full.index), equities(debug.index)
        del full, debug
        for name, fields in panels.items():
            path = root / f"panels/{name}.parquet"
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if name in optional_by_panel:
                opt_key, opt_schema = optional_by_panel[name]
                if digest != opt_schema["sha256"]:
                    raise ValueError(f"{opt_key} checksum mismatch: {path}")
                rows = opt_schema["rows"]
            else:
                if any(doc.get("sha256", {}).get(path.name, digest) != digest for doc in tier):
                    raise ValueError(f"Tier 1 checksum mismatch: {path}")
                rows = tier[1]["rows"]
            frame = pd.read_parquet(path)
            if len(frame) != rows:
                raise ValueError(f"{name} row count mismatch: {path}")
            if not frame.index.is_monotonic_increasing or not frame.index.is_unique:
                raise ValueError(f"Unsorted or duplicate coordinates: {path}")
            frame = frame.loc["2008-12-29":common_end] if common_end is not None else frame.loc["2008-12-29":]
            frame.index = frame.index.remove_unused_levels()
            if list(frame) != fields:
                if name in optional_by_panel:
                    raise ValueError(f"Invalid {name} columns: {path}")
                frame = frame.loc[:, fields]
            if frame.index.names != full_index.names or not frame.index.equals(full_index):
                missing, extra = full_index.difference(frame.index), frame.index.difference(full_index)
                raise ValueError(f"{name} equity grid mismatch: missing={len(missing)} {list(missing[:5])}, "
                                 f"extra={len(extra)} {list(extra[:5])}")
            frame = frame.astype(INDUSTRY if name == "daily_industry" else "float32", copy=False)
            if name == "daily_industry":
                for col in ("industry_code", "industry_name"):
                    frame[col] = frame[col].to_numpy(dtype="object", na_value=None)
            if name == "daily_margin":
                frame = lag_margin(frame, root, full_index)
            write(frame, out / f"{name}_all.h5", *generations)
            write(frame.loc[debug_index], out / f"{name}_debug.h5", *generations)
            del frame


if __name__ == "__main__":
    generate()
