import qlib

qlib.init(provider_uri="~/.qlib/qlib_data/cn_data")

from qlib.data import D

instruments = D.instruments()
fields = ["$open", "$close", "$high", "$low", "$volume", "$factor"]
data = D.features(instruments, fields, freq="day").swaplevel().sort_index().loc["2008-12-29":].sort_index()

data.to_hdf("./daily_pv_all.h5", key="data")


fields = ["$open", "$close", "$high", "$low", "$volume", "$factor"]
data = (
    D.features(instruments, fields, start_time="2012-01-01", end_time="2019-12-31", freq="day")
    .swaplevel()
    .sort_index()
)
instrument_index = data.index.get_level_values("instrument")
debug_instruments = instrument_index.unique()[:100]
data = data.loc[instrument_index.isin(debug_instruments)]

data.to_hdf("./daily_pv_debug.h5", key="data")
