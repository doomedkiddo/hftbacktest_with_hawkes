import os.path
from datetime import datetime, timedelta

import numpy as np
import polars as pl
from hftbacktest import EXCH_EVENT, LOCAL_EVENT
from numba import njit

date_from = 20250801
date_to = 20250823

# Target symbol used to generate order latency based on its feed data latency.
# To obtain realistic backtesting results, it is best to use the actual historical order latency for each pair.
# For example purposes, we use the feed latency of one pair as the order latency.
symbol = 'VINE-USDT-SWAP'

# Fixed order latency values in nanoseconds (2ms = 2,000,000 nanoseconds)
fixed_entry_latency = 2_000_000
fixed_resp_latency = 2_000_000

# The path for the converted npz files for the Rust version.
npz_path = 'converted_data'

# The path for the generated latency files for the Rust version.
latency_path = 'latency_data'


@njit
def generate_order_latency_nb(data, order_latency, fixed_entry_latency, fixed_resp_latency):
    for i in range(len(data)):
        exch_ts = data[i].exch_ts
        local_ts = data[i].local_ts

        # Use fixed latency values instead of calculating from feed latency
        order_entry_latency = fixed_entry_latency
        order_resp_latency = fixed_resp_latency

        req_ts = local_ts
        order_exch_ts = req_ts + order_entry_latency
        resp_ts = order_exch_ts + order_resp_latency

        order_latency[i].req_ts = req_ts
        order_latency[i].exch_ts = order_exch_ts
        order_latency[i].resp_ts = resp_ts


def generate_order_latency(feed_file, output_file=None, fixed_entry_latency=2_000_000, fixed_resp_latency=2_000_000):
    data = np.load(feed_file)['data']
    df = pl.DataFrame(data)

    df = df.filter(
        (pl.col('ev') & EXCH_EVENT == EXCH_EVENT) & (pl.col('ev') & LOCAL_EVENT == LOCAL_EVENT)
    ).with_columns(
        pl.col('local_ts').alias('ts')
    ).group_by_dynamic(
        'ts', every='1000000000i'
    ).agg(
        pl.col('exch_ts').last(),
        pl.col('local_ts').last()
    ).drop('ts')

    data = df.to_numpy(structured=True)

    order_latency = np.zeros(
        len(data),
        dtype=[('req_ts', 'i8'), ('exch_ts', 'i8'), ('resp_ts', 'i8'), ('_padding', 'i8')]
    )
    generate_order_latency_nb(data, order_latency, fixed_entry_latency, fixed_resp_latency)

    if output_file is not None:
        np.savez_compressed(output_file, data=order_latency)

    return order_latency


date = datetime.strptime(str(date_from), '%Y%m%d')
date_to = datetime.strptime(str(date_to), '%Y%m%d')
while date <= date_to:
    yyyymmdd = date.strftime('%Y-%m-%d')
    print(f'Generating order latency for {yyyymmdd} from the feed latency')
    try:
        generate_order_latency(
            os.path.join(npz_path, f'{symbol}_{yyyymmdd}.npz'),
            output_file=os.path.join(latency_path, f'latency_{yyyymmdd}.npz'),
            fixed_entry_latency=fixed_entry_latency,
            fixed_resp_latency=fixed_resp_latency
        )
    except Exception as e:
        print(e, yyyymmdd)
    date += timedelta(days=1)
