# Daily factor inputs

Read fixed HDF5 with `pd.read_hdf("daily_pv.h5", key="data")`. Each file has a sorted unique
`(datetime, instrument)` MultiIndex. Use only files supplied in this workspace.

## daily_pv.h5

The six float32 columns are adjusted prices `$open`, `$close`, `$high`, `$low`, adjusted share
volume `$volume` and the complete price-adjustment multiplier `$factor`, including instrument
normalization. For finite positive prices and multipliers, nominal close in CNY per share
is `$close / $factor`. Use nominal prices across stocks and adjusted prices for returns.
Raw traded shares equal `$volume * $factor`. The product `$close * $volume` approximates
traded value at the closing price.

## Optional equity panels

These files exclude benchmark indices in daily_pv.h5. Compute cross-sectional statistics
on equities. Reindex the final factor to `daily_pv.index` to retain every target row, including
rows with missing values.

**daily_basic.h5** has nine float32 columns. Actual turnover amount `$amount` is in CNY,
`$turn` in percent, and `$float_mv` is the VWAP-based float-value proxy in CNY,
`$amount / ($turn / 100)`. Halts, zero turnover or invalid operands give a NaN proxy.
Valuations may remain available during suspensions. Preserve signed multiples
`$pe_ttm`, `$pb_mrq`, `$ps_ttm`, `$pcf_ncf_ttm`. The ST flag `$is_st` is 0 or 1 and
`$listed_days` counts calendar days since IPO, starting at zero.

**daily_industry.h5** contains `industry_code` and `industry_name` (object),
`industry_id` (nullable float64, categorical only, never rank or treat as ordinal)
and `industry_update_date` (datetime64[ns]). Use the backward as-of labels without
backfilling. Mask dates before 2013-03-25 **before** rolling or cross-sectional industry
operations to use the single CSRC 2012 coded regime. Handle null groups, singletons and
zero dispersion. Publication timing is uncertified (`strict_pit_certified=False`).
The 2012-12-31 update predates publication on 2013-01-07. Exclude industry inputs for
strict point-in-time use.

## Output

Write one numeric column on the full PV index with `df.to_hdf("result.h5", key="data")`.
