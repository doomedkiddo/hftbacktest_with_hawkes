import multiprocessing
import os.path
import os
import glob
import re
import sys

from hftbacktest.data.utils import tardis

# Tardis data includes an SOD snapshot in every incremental file. Therefore, if you are processing the SOD snapshot,
# there is no need to input a separate initial snapshot. However, having the SOD snapshot in the feed file slows down
# the backtesting process. We process the SOD snapshot only for the date when we begin our backtesting.
sod_date = 20250801

# The path for the Tardis csv files.
csv_path = 'datasets'

# The path for the converted npz files for the Rust version.
npz_path = 'converted_data'

# Data conversion requires a lot of memory. Check the memory usage before you run, and choose the appropriate number of
# processors
num_processors = 8

# Depending on the size of the pairs data, you may need to increase the buffer size, which is the number of events for
# the day.
buffer_size = 100_000_000


# Print startup information
print(f"Starting data conversion process...")
print(f"Input path: {csv_path}")
print(f"Output path: {npz_path}")
print(f"Number of processors: {num_processors}")
print(f"Buffer size: {buffer_size:,}")
print(f"SOD date: {sod_date}")
print("-" * 50)


# Converts the downloaded Tardis data into a format that can be consumed by hftbacktest (Rust version).
def convert(in_path, out_path, exchange, symbol, yyyymmdd, sod):
    print(f"Processing {symbol} for {yyyymmdd} (SOD: {sod})...")
    files = [
        os.path.join(in_path, f'{exchange}_incremental_book_L2_{yyyymmdd}_{symbol}.csv.gz'),
        os.path.join(in_path, f'{exchange}_trades_{yyyymmdd}_{symbol}.csv.gz')
    ]
    try:
        tardis.convert(
            files,
            output_filename=os.path.join(out_path, f'{symbol}_{yyyymmdd}.npz'),
            buffer_size=buffer_size,
            snapshot_mode='process' if sod else 'ignore',
        )
        # Deletes the input csv files.
        for file in files:
            if os.path.exists(file):
                os.remove(file)
        print(f"Completed {symbol} for {yyyymmdd}")
    except Exception as e:
        print(f"Error processing {exchange} {symbol} {yyyymmdd}: {e}", file=sys.stderr)


args = []
pat = re.compile(r'^([\w\-]+)_incremental_book_L2_([0-9]{4}-[0-9]{2}-[0-9]{2})_([\w\-]+)\.csv\.gz$')
for file in glob.glob(os.path.join(csv_path, '*.csv.gz')):
    match = pat.match(os.path.basename(file))
    if match is not None:
        exchange = match.group(1)
        yyyymmdd = match.group(2)
        symbol = match.group(3)
        args.append((csv_path, npz_path, exchange, symbol, yyyymmdd, yyyymmdd == sod_date))

print(f"Found {len(args)} file sets to process")
print("=" * 50)

# Create the output directory if it doesn't exist
os.makedirs(npz_path, exist_ok=True)

if not args:
    print("No files found to process. Exiting.")
    sys.exit(0)

with multiprocessing.Pool(num_processors) as pool:
    pool.starmap(convert, args)

print("=" * 50)
print(f"Data conversion completed successfully!")
print(f"Processed {len(args)} file sets.")
