#!/usr/bin/env bash
# Follows the `kintsugi` skill in a new project, using nothing but its assets.
#
#     plugins/kintsugi/tests/lifecycle.sh [folder]
set -euo pipefail

root=$(cd "$(dirname "$0")/../../.." && pwd)
assets="$root/plugins/kintsugi/skills/kintsugi/assets"
project="${1:-$(mktemp -d)}/my-package"

cargo new --quiet --lib --vcs none "$project"
cd "$project"

# Step 1 of the skill, with this checkout in place of GitHub.
sed '/^\[dependencies\]$/d' Cargo.toml > Cargo.toml.new && mv Cargo.toml.new Cargo.toml
cat "$assets/Cargo.toml" - >> Cargo.toml <<END

[patch."https://github.com/kamilrybacki/kintsugi"]
kintsugi = { path = "$root/lib" }
compiler = { path = "$root/compiler" }
END
mkdir -p .cargo src/bin
cp "$assets/build.rs" .
cp "$assets/config.toml" .cargo/
cp "$assets/kintsugi.rs" src/bin/

# Step 2.
cp "$assets/health.rs" src/
echo 'pub mod health;' > src/lib.rs

echo "== without weights the normal build explains itself"
if cargo build --quiet 2> error.txt; then echo "should have failed"; exit 1; fi
grep "has no frozen weights" error.txt

echo "== status"
cargo kintsugi status

# Step 3. A script stands in for whoever labels.
answer() {
  awk -F, 'NR == 1 { print; next } $4 != "" { print; next }
    { print $1 "," $2 "," $3 "," (($2 > 100 || ($1 > 90 && $2 > 5)) ? "true" : "false") }'
}
label() { cargo kintsugi sample needs_attention "$@" 2> /dev/null | answer | cargo kintsugi label needs_attention -; }
echo "== label"
label -n 150

echo "== freeze"
for _ in 1 2 3 4 5; do
  if cargo kintsugi freeze needs_attention; then break; fi
  label -n 60 --near-failures
done

# Steps 4 and 5.
echo "== check, test, build"
cargo kintsugi check --json
cargo kintsugi call needs_attention 50 400 false
cargo test --quiet
cargo build --quiet --release
if cargo tree --edges features | grep -q online-tuning; then echo "tuning code in a normal build"; exit 1; fi
echo "== done"
