"""
Tardis Data Download and Processing Module

This module provides functionality to download and process market data from Tardis API.
It includes utilities for symbol discovery, data downloading, caching, and processing.

Security Note: API key should be stored in environment variables or config files,
not hardcoded in the source code.
"""

# Standard library imports
import gzip
import os
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from functools import wraps
from pathlib import Path
from typing import Literal

# Third-party imports
import pandas as pd
from decorator import decorator
from tardis_dev import datasets, get_exchange_details
from tqdm import tqdm

# Local imports
try:
    from a1factor.core.formating import Symbol
    from a1factor.core.utils.config import GLOBAL_HTTP_PROXY
except ImportError:
    # Fallback if a1factor is not available
    class Symbol:
        def __init__(self, symbol_id: str):
            self.id = symbol_id
            parts = symbol_id.split('-')
            self.target = parts[0] if len(parts) > 0 else symbol_id
            self.quote = parts[1] if len(parts) > 1 else ''

        @property
        def full_name(self):
            return self.id

    GLOBAL_HTTP_PROXY = "http://localhost:12334"

# Configuration
# TODO: Move API key to environment variable or config file for security
API_KEY = "TD.KDeubOKBOaOItHn6.rq2Tkeqseo2dt9x.rz-lob9od0fD--Y.2LWH9ZScU7GUvW3.dWSpVV5T-vKB6Mf.TGq-"


# ============================================================================
# Symbol Discovery Functions
# ============================================================================

def get_symbols(exchange: str, start_date: datetime, end_date: datetime):
    """
    Use Tardis API to get available symbols for the given exchange and period.

    Args:
        exchange: Exchange name (e.g., 'binance', 'bybit')
        start_date: Start date for symbol availability check
        end_date: End date for symbol availability check

    Yields:
        Symbol: Available symbols for the specified period
    """
    exchange_details = get_exchange_details(exchange)
    for symbol in exchange_details['datasets']['symbols']:
        available_since = datetime.fromisoformat(symbol['availableSince'])
        available_to = datetime.fromisoformat(symbol['availableTo'])

        if available_since <= start_date <= available_to:
            yield Symbol(symbol['id'])


# ============================================================================
# Data Download Functions
# ============================================================================

def download(
    exchanges: list[str],
    symbols: list[Symbol],
    from_date: str,
    to_date: str,
    data_dir: str,
    data_types: str | list[str] = ['incremental_book_L2', 'trades'],
    http_proxy: str = GLOBAL_HTTP_PROXY
):
    """
    Download market data from Tardis API.

    Args:
        exchanges: List of exchange names
        symbols: List of Symbol objects to download
        from_date: Start date in 'YYYY-MM-DD' format
        to_date: End date in 'YYYY-MM-DD' format
        data_dir: Directory to save downloaded data
        data_types: Types of data to download
        http_proxy: HTTP proxy configuration
    """
    symbol_strings = [symbol.full_name for symbol in symbols]

    for exchange in exchanges:
        datasets.download(
            exchange=exchange,
            data_types=data_types,
            from_date=from_date,
            to_date=to_date,
            symbols=tqdm(symbol_strings, colour='green'),
            api_key=API_KEY,
            download_dir=data_dir,
            get_filename=lambda *args, **kwargs: data_fn(*args, **kwargs).with_suffix('.csv.gz'),
            http_proxy=http_proxy
        )


# ============================================================================
# File Path Utilities
# ============================================================================

def data_fn(exchange: str, data_type: str, date: datetime, symbol: str, format: str = None) -> Path:
    """
    Generate filename for market data file.

    Args:
        exchange: Exchange name
        data_type: Type of data (trades, incremental_book_L2)
        date: Date of the data
        symbol: Symbol identifier
        format: File format (unused, kept for compatibility)

    Returns:
        Path: Generated filename path
    """
    return Path(f"{exchange}_{data_type}_{date.strftime('%Y-%m-%d')}_{symbol}")


def data_path(
    exchange: str,
    data_type: Literal['trades', 'incremental_book_L2'],
    date: datetime,
    symbol: Symbol,
    data_dir: Path
) -> Path:
    """
    Generate full path for market data file.

    Args:
        exchange: Exchange name
        data_type: Type of data
        date: Date of the data
        symbol: Symbol object
        data_dir: Base directory for data files

    Returns:
        Path: Full path to the data file
    """
    return data_dir / data_fn(
        exchange=exchange,
        data_type=data_type,
        date=date,
        symbol=symbol.full_name
    )


# ============================================================================
# Decorator Functions
# ============================================================================

def range_date(freq: str = 'D', agg_fn=None):
    """
    Decorator to apply a function over a date range with parallel processing.

    Args:
        freq: Frequency for date range (default: 'D' for daily)
        agg_fn: Aggregation function to combine results

    Returns:
        Decorated function that processes date ranges
    """
    def _range_date(fn):
        def wrapper(*args, start_date=None, end_date=None, workers=5, **kwargs):
            if start_date is None and end_date is None:
                return fn(*args, **kwargs)

            dates = list(pd.date_range(start_date, end_date, freq=freq))
            ret = [None] * len(dates)

            with ThreadPoolExecutor(max_workers=workers) as executor:
                futures = {}
                for i, date in enumerate(dates):
                    kwargs['date'] = date
                    futures[executor.submit(fn, *args, **kwargs)] = i

                for f in tqdm(as_completed(futures), total=len(futures)):
                    ret[futures[f]] = f.result()

            return agg_fn(ret) if agg_fn is not None else ret
        return wrapper
    return _range_date


def exampled(path: str):
    """
    Decorator to cache function results and provide example data access.

    Args:
        path: Path to save/load cached results

    Returns:
        Decorated function with caching and example access
    """
    def _exampled(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            ret = fn(*args, **kwargs)
            ret.to_pickle(path)
            return ret

        def example():
            return pd.read_pickle(path)

        wrapper.example = example
        return wrapper
    return _exampled


def cached(get_path):
    """
    Decorator to cache function results based on dynamic path generation.

    Args:
        get_path: Function to generate cache path from function arguments

    Returns:
        Decorated function with caching capability
    """
    @decorator
    def wrapper(fn, *args, **kwargs):
        path = get_path(*args, **kwargs)
        if Path(path).exists():
            return pd.read_pickle(path)

        ret = fn(*args, **kwargs)
        ret.to_pickle(path)
        return ret
    return wrapper


# ============================================================================
# Data Processing Functions
# ============================================================================

@range_date(freq='D', agg_fn=pd.concat)
def get_data(
    date: datetime,
    exchange: str,
    symbol: Symbol,
    data_dir: Path,
    data_type: Literal['incremental_book_L2', 'trades']
) -> pd.DataFrame:
    """
    Get market data for a specific date, downloading if necessary.

    Args:
        date: Date to get data for
        exchange: Exchange name
        symbol: Symbol object
        data_dir: Directory containing data files
        data_type: Type of data to retrieve

    Returns:
        DataFrame: Market data with processed timestamps
    """
    path = data_path(
        exchange=exchange,
        data_type=data_type,
        date=date,
        symbol=symbol,
        data_dir=data_dir
    )

    # Check if uncompressed file exists
    csv_path = path.with_suffix('.csv')
    gz_path = path.with_suffix('.csv.gz')

    if csv_path.exists():
        # File already uncompressed
        pass
    elif gz_path.exists():
        # Uncompress existing file
        _uncompress_file(gz_path, csv_path)
    else:
        # Download and uncompress
        download(
            [exchange],
            [symbol],
            date.strftime('%Y-%m-%d'),
            date.strftime('%Y-%m-%d'),
            str(data_dir),
            [data_type]
        )
        _uncompress_file(gz_path, csv_path)

    # Load and process data
    df = pd.read_csv(csv_path)
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='us')
    return df


def _uncompress_file(gz_path: Path, csv_path: Path):
    """
    Uncompress a gzipped file.

    Args:
        gz_path: Path to compressed file
        csv_path: Path for uncompressed file
    """
    with gzip.open(gz_path, 'rb') as f_in:
        with open(csv_path, 'wb') as f_out:
            shutil.copyfileobj(f_in, f_out)


# ============================================================================
# Usage Example
# ============================================================================

if __name__ == "__main__":
    # Example usage of the download function with proxy
    # The script is configured to use local proxy at http://localhost:12334
    import datetime

    # Example: Download data for a specific symbol and date range
    download(
        exchanges=['okex-swap'],
        symbols=[Symbol('VINE-USDT-SWAP')],
        from_date='2025-08-01',
        to_date='2025-08-24',
        data_dir='./datasets',
        data_types=['trades', 'incremental_book_L2']
    )

    # Example: Get data for a specific date
    # data = get_data(
    #     date=datetime.datetime(2023, 1, 1),
    #     exchange='binance',
    #     symbol=Symbol('BTC-USDT'),
    #     data_dir=Path('./tardis_data'),
    #     data_type='trades'
    # )
    pass