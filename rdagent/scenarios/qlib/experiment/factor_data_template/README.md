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

The benchmark instruments `SH000300` (CSI 300), `SH000903` (CSI 100) and `SH000905`
(CSI 500) are included in daily_pv.h5. Use their returns for rolling beta, idiosyncratic
residual returns or volatility, and large-vs-mid style spreads.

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
zero dispersion.

**daily_margin.h5** has nine float32 columns. Financing balance `$rz_balance`, purchases
`$rz_buy`, repayments `$rz_repay`, net purchases `$rz_net_buy`, securities lending balance
`$rq_balance` and combined balance `$rzrq_balance` are in CNY. Outstanding shares
`$rq_volume`, short sales `$rq_sell` and returns `$rq_repay` are in shares.
The signed flows are `$rz_net_buy`, `$rz_repay` and `$rq_repay`. Both repayment fields
can be negative on corporate-action or split dates.

Margin data is already shifted forward one trading day. Row T holds T-1 exchange data
disclosed before T opens. Do not add another `shift(1)` for disclosure lag. Dates before
2010-04-01 and non-margin equities are NaN. Avoid blanket `fillna(0)`. Coverage jumps
after the 2019-08 expansion.

**daily_moneyflow.h5** has nine float32 columns in CNY, available post-close on trade
date T (no extra disclosure lag). Eight non-negative order-size tier amounts split buy
and sell turnover into small (`$mf_buy_sm`, `$mf_sell_sm`), medium (`$mf_buy_md`,
`$mf_sell_md`), large (`$mf_buy_lg`, `$mf_sell_lg`), and extra-large (`$mf_buy_elg`,
`$mf_sell_elg`); `$mf_net_active` is signed active-buy minus active-sell net inflow.
Use `$mf_net_active` for active net flow rather than `sum(buy_*) - sum(sell_*)` (which
is identically zero on SZ and post-2019 SH, and ~0.8% noisy on SH in 2016-02..2019-01).
Fixed order-size thresholds drift across years; normalize tier amounts by turnover or
market cap and compare cross-sectionally. Dates before 2010-03-31 and halted days are
NaN; early 2010-2011 rows may have NaN `$mf_net_active`.

**daily_fundamental.h5** has thirteen float32 columns, strictly point-in-time aligned
to `trade_date >= effective_ann_date` (as-first-reported, no restatement lookahead).
All ratios and growth rates are decimals (e.g. `0.15` = 15%, not percent) and free of
YTD cumulative sawtooth: `$roe_ttm`, `$q_roe`, `$q_gross_margin`, `$ocf_to_rev_ttm`,
`$accrual_ratio`, `$q_profit_yoy`, `$q_sales_yoy`, `$debt_to_assets`. Financials have
NaN `$q_gross_margin`, and negative-equity stocks have NaN `$roe_ttm`. Four pre-report
columns (`$pre_report_ep` using PIT implied-TTM net profit over total market cap,
`$forecast_yoy_mid`, `$forecast_yoy_spread`, and signed directional `$forecast_type` in
`[-4, +4]`, positive for upward/turnaround and negative for downward/loss) are populated
only during active pre-report windows and reset to NaN when the corresponding formal
report is disclosed; do not blanket `fillna(0)`. `$days_since_report` counts trading
days elapsed since the latest formal or pre-report disclosure (0 on the first trading
day at or after announcement).

## Output

Write one numeric column on the full PV index with `df.to_hdf("result.h5", key="data")`.
