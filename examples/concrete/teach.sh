#!/bin/sh
# Labels, trains and measures everything again, from the measured strengths to the frozen weights.
set -eu
cd "$(dirname "$0")"

data=${1:-target-data}
if [ ! -d "$data" ]; then
    git clone --quiet --depth 1 --filter=blob:none --sparse https://github.com/stedy/Machine-Learning-with-R-datasets "$data"
    git -C "$data" sparse-checkout set --no-cone /concrete.csv
fi

rm -rf .nemalite nemalite.lock
cargo run --quiet --release --features tune --bin strength -- labels "$data/concrete.csv" |
    cargo nemalite label strong_enough -
cargo nemalite freeze strong_enough
cargo run --quiet --release --bin strength -- measure "$data/concrete.csv"
