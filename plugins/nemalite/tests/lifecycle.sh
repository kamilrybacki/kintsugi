#!/usr/bin/env bash
# Follows the `nemalite` skill in a new project, using nothing but its assets.
#
#     plugins/nemalite/tests/lifecycle.sh [folder]
set -euo pipefail

root=$(cd "$(dirname "$0")/../../.." && pwd)
assets="$root/plugins/nemalite/skills/nemalite/assets"
project="${1:-$(mktemp -d)}/my-package"

cargo new --quiet --lib --vcs none "$project"
cd "$project"

# Step 1 of the skill, with this checkout in place of GitHub.
sed '/^\[dependencies\]$/d' Cargo.toml > Cargo.toml.new && mv Cargo.toml.new Cargo.toml
cat "$assets/Cargo.toml" - >> Cargo.toml <<END

[patch."https://github.com/kamilrybacki/nemalite"]
nemalite = { path = "$root/lib" }
compiler = { path = "$root/compiler" }
END
mkdir -p .cargo src/bin
cp "$assets/build.rs" .
cp "$assets/config.toml" .cargo/
cp "$assets/nemalite.rs" src/bin/

# Step 2.
cp "$assets/health.rs" src/
echo 'pub mod health;' > src/lib.rs

echo "== without weights the normal build explains itself"
if cargo build --quiet 2> error.txt; then echo "should have failed"; exit 1; fi
grep "has no frozen weights" error.txt

echo "== status"
cargo nemalite status

# Step 3. A script stands in for whoever labels.
answer() {
  awk -F, 'NR == 1 { print; next } $4 != "" { print; next }
    { print $1 "," $2 "," $3 "," (($2 > 100 || ($1 > 90 && $2 > 5)) ? "true" : "false") }'
}
label() { cargo nemalite sample needs_attention "$@" 2> /dev/null | answer | cargo nemalite label needs_attention -; }
echo "== label"
label -n 150

echo "== freeze"
for _ in 1 2 3 4 5; do
  if cargo nemalite freeze needs_attention; then break; fi
  label -n 60 --near-failures
done

# Steps 4 and 5.
echo "== check, test, build"
cargo nemalite check --json
cargo nemalite call needs_attention 50 400 false
cargo test --quiet
cargo build --quiet --release
if cargo tree --edges features | grep -q online-tuning; then echo "tuning code in a normal build"; exit 1; fi

# A program that writes down what became of its decisions: https://kamilrybacki.github.io/nemalite/#feedback
echo "== decide and learn from it"
sed -i.bak 's/^\(nemalite = { git = .*\) }$/\1, features = ["feedback"] }/' Cargo.toml
cat > src/main.rs <<END
use my_package::health::{Health, needs_attention};
use nemalite::feedback::{self, FileLog};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    feedback::install(FileLog::in_folder("decisions"))?;
    for step in 0..200 {
        let errors_per_minute = f32::from(step as u8) * 2.0;
        let host = Health { cpu: 40.0, errors_per_minute, in_maintenance: false };
        let decision = needs_attention::decide(host);
        // In truth it takes 120 errors, not 100.
        match step % 4 {
            0 => {} // Nobody has looked at it.
            1 => decision.should_have_been(errors_per_minute > 120.0),
            2 => decision.cost(|yes| match (yes, errors_per_minute > 120.0) {
                (true, false) => 5.0,
                (false, true) => 60.0,
                _ => 0.0,
            }),
            _ => {
                let later = decision.keep();
                needs_attention::recall(&later)?.should_have_been(errors_per_minute > 120.0);
            }
        }
    }
    assert_eq!(feedback::errors(), 0, "{:?}", feedback::last_error());
    Ok(())
}
END
cargo run --quiet --release --bin my-package
cargo nemalite review needs_attention decisions -n 10 > review.csv
test "$(wc -l < review.csv)" -eq 11
awk -F, 'NR == 1 { print; next } { print $1 "," $2 "," $3 "," ($2 > 120 ? "true" : "false") }' review.csv |
  cargo nemalite label needs_attention - --by person
cargo nemalite learn needs_attention decisions
cargo nemalite freeze
cargo nemalite check
grep -q ",person" .nemalite/labels/*.csv
git -c init.defaultBranch=main init --quiet . && test -z "$(git status --porcelain decisions)" && rm -rf .git
rm -r decisions src/main.rs

# The same function, sealed: https://kamilrybacki.github.io/nemalite/#sealed
echo "== seal"
sed -i.bak -e 's/^\(nemalite = { git = .*features = \["feedback"\)/\1, "sealed"/;t' -e 's/\["cli"\]/["cli", "sealed"]/' Cargo.toml
sed -i.bak 's/^    eval_suite = /    sealed,&/' src/health.rs
if cargo nemalite freeze 2> error.txt; then echo "should have wanted a key"; exit 1; fi
grep "NEMALITE_KEY" error.txt
NEMALITE_KEY=$(cargo nemalite key)
export NEMALITE_KEY
cargo nemalite freeze
cargo nemalite check
if ls .nemalite/*/*.csv .nemalite/*/*.bin 2> /dev/null; then echo "still readable"; exit 1; fi

echo "== a sealed program needs its key"
cat > src/main.rs <<END
use my_package::health::{Health, needs_attention};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    needs_attention::unlock()?;
    let host = Health { cpu: 40.0, errors_per_minute: 400.0, in_maintenance: false };
    println!("{}", needs_attention(host));
    Ok(())
}
END
cargo test --quiet
cargo build --quiet --release
program=target/release/my-package
test "$($program)" = true
if env -u NEMALITE_KEY $program 2> error.txt; then echo "ran without a key"; exit 1; fi
cat error.txt
if NEMALITE_KEY=$(cargo nemalite key 2> /dev/null) $program 2> error.txt; then echo "ran with another key"; exit 1; fi
cat error.txt

echo "== done"
