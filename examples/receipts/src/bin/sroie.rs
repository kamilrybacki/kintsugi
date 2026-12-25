//! Learns from the SROIE receipts and measures the result, see the README.
//!
//! `sroie labels <data> <function> [group]` prints labels as CSV for `cargo kintsugi label <function> -`.
//! They leave the group out, except for `needs_a_look`, which only learns from that group.
//! `sroie mistakes <data> <group>` lists what goes wrong in a group.
//! `sroie measure <data>` compares records with the answers people gave.

use std::collections::BTreeMap;
use std::error::Error;
use std::fs;
use std::path::Path;

use kintsugi::encoding::FeatureEncode;
use receipts::decisions::{Amount, Heading, Reading};
use receipts::reader::{Record, amounts, headings, last_total, read, read_unchecked};
use receipts::scan::Page;
use receipts::text::{Date, find_amounts, find_date, squeeze, without_registration};

/// What a receipt is used for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Part {
    /// Four in five shops, in groups of about the same size. `needs_a_look` has to see mistakes on receipts
    /// that are new to the other functions, so those take turns learning without one of the groups.
    Teach { group: u64 },
    /// Only for measuring.
    Test,
}

const GROUPS: u64 = 5;

impl Part {
    /// All receipts of a shop are in the same part. Otherwise the test would mostly show shops that the
    /// networks already know.
    fn of(shop: &str) -> Self {
        let hash = (shop.bytes()).fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
        }) >> 32;
        match hash % 10 {
            0..=7 => Self::Teach {
                group: hash / 10 % GROUPS,
            },
            _ => Self::Test,
        }
    }
}

struct Example {
    name: String,
    part: Part,
    page: Page,
    shop: String,
    address: String,
    date: Option<Date>,
    total: Option<u32>,
}

impl Example {
    /// Shop, date and total.
    fn agrees(&self, record: &Record) -> [bool; 3] {
        [
            squeeze(&record.shop) == self.shop,
            record.date == self.date,
            record.total == self.total,
        ]
    }
}

/// Everything to learn from, except one group.
fn without(examples: &[Example], left_out: Option<u64>) -> Vec<&Example> {
    (examples.iter())
        .filter(|example| match example.part {
            Part::Teach { group } => left_out != Some(group),
            Part::Test => false,
        })
        .collect()
}

fn only(examples: &[Example], part: Part) -> Vec<&Example> {
    (examples.iter())
        .filter(|example| example.part == part)
        .collect()
}

fn load(data: &Path) -> Result<Vec<Example>, Box<dyn Error>> {
    let mut files: Vec<_> = fs::read_dir(data.join("box"))?
        .map(|entry| entry.map(|entry| entry.path()))
        .collect::<Result<_, _>>()?;
    files.sort();
    (files.iter())
        .map(|file| {
            let name = file.file_stem().unwrap_or_default().to_string_lossy();
            let answer = fs::read_to_string(data.join("key").join(format!("{name}.json")))?;
            let field = |name: &str| field(&answer, name);
            let mut total = field("total");
            if !total.contains('.') {
                total.push_str(".00");
            }
            let shop = squeeze(&field("company"));
            Ok(Example {
                part: Part::of(&shop),
                name: name.to_string(),
                page: Page::parse(&String::from_utf8_lossy(&fs::read(file)?)),
                shop,
                address: squeeze(&field("address")),
                date: find_date(&field("date")),
                total: find_amounts(&total).first().copied(),
            })
        })
        .collect()
}

/// The answers are flat JSON objects with one field per line.
fn field(json: &str, name: &str) -> String {
    (json.lines())
        .find_map(|line| line.trim().strip_prefix(&format!("\"{name}\": \"")))
        .map(|rest| {
            rest.trim_end_matches(',')
                .trim_end_matches('"')
                .replace("\\\"", "\"")
        })
        .unwrap_or_default()
}

/// Different receipts can look the same to a function. The more frequent answer wins.
#[derive(Default)]
struct Labels(BTreeMap<String, [usize; 2]>);

impl Labels {
    fn add<T: FeatureEncode>(&mut self, input: &T, answer: bool) {
        let values: Vec<_> = (kintsugi::encoding::natural(input).iter())
            .map(f32::to_string)
            .collect();
        self.0.entry(values.join(",")).or_default()[usize::from(answer)] += 1;
    }

    fn print<T: FeatureEncode>(&self, output: &str) {
        let names: Vec<_> = T::FEATURES.iter().map(|feature| feature.name).collect();
        println!("{},={output}", names.join(","));
        for (input, [no, yes]) in &self.0 {
            println!("{input},{}", u8::from(yes > no));
        }
    }
}

fn labels(examples: &[Example], function: &str, group: Option<u64>) -> Result<(), Box<dyn Error>> {
    let mut labels = Labels::default();
    let teach = without(examples, group);
    match function {
        "names_the_shop" | "part_of_address" => {
            for example in &teach {
                let answer = if function == "names_the_shop" {
                    &example.shop
                } else {
                    &example.address
                };
                for (piece, heading) in headings(&example.page) {
                    let text = squeeze(&without_registration(&piece.text));
                    labels.add(&heading, text.len() > 2 && answer.contains(&text));
                }
            }
            labels.print::<Heading>(if function == "names_the_shop" {
                "yes"
            } else {
                "value"
            });
        }
        "looks_like_total" => {
            for example in teach {
                for (cents, amount) in amounts(&example.page) {
                    labels.add(&amount, Some(cents) == example.total);
                }
            }
            labels.print::<Amount>("yes");
        }
        "needs_a_look" => {
            let group =
                group.ok_or("`needs_a_look` learns from the group the others haven't seen")?;
            for example in only(examples, Part::Teach { group }) {
                let (record, reading) = read_unchecked(&example.page);
                labels.add(&reading, example.agrees(&record) != [true; 3]);
            }
            labels.print::<Reading>("yes");
        }
        _ => return Err(format!("no function called `{function}`").into()),
    }
    Ok(())
}

/// What people write when they are asked for a quick solution.
fn by_rules(page: &Page) -> (String, Option<u32>) {
    let shop = page
        .rows
        .first()
        .map(|row| without_registration(&row.text()))
        .unwrap_or_default();
    (shop, last_total(page))
}

fn measure(examples: &[Example]) {
    let unseen = only(examples, Part::Test);
    let share = |name: &str, right: usize, of: usize| {
        println!(
            "{name:<34}{right:>4} of {of:<4} {:>5.1}%",
            100.0 * right as f32 / of.max(1) as f32
        );
    };
    let count = |test: &dyn Fn(&Example) -> bool| unseen.iter().filter(|e| test(e)).count();
    let records: Vec<_> = unseen.iter().map(|&e| (e, read(&e.page))).collect();
    let right = |field: usize| records.iter().filter(|(e, r)| e.agrees(r)[field]).count();

    share(
        "shop, first row",
        count(&|e| squeeze(&by_rules(&e.page).0) == e.shop),
        unseen.len(),
    );
    share("shop, network", right(0), unseen.len());
    let address = records
        .iter()
        .filter(|(e, r)| squeeze(&r.address) == e.address)
        .count();
    share("address, network", address, unseen.len());
    share("date, ordinary code", right(1), unseen.len());
    share(
        "total, last row that says TOTAL",
        count(&|e| by_rules(&e.page).1 == e.total),
        unseen.len(),
    );
    share("total, network", right(2), unseen.len());

    // One shop may have many receipts that all look the same. Here every shop counts once.
    let mut shops = BTreeMap::<&str, Vec<[bool; 3]>>::new();
    for (example, record) in &records {
        (shops.entry(&example.shop).or_default()).push(example.agrees(record));
    }
    for (field, name) in ["shop", "date", "total"].iter().enumerate() {
        let sum: f32 = (shops.values())
            .map(|all| all.iter().filter(|right| right[field]).count() as f32 / all.len() as f32)
            .sum();
        let mean = 100.0 * sum / shops.len() as f32;
        println!("{name:<6} average of {} shops {mean:>17.1}%", shops.len());
    }

    let correct = |(e, r): &(&Example, Record)| e.agrees(r) == [true; 3];
    let (check, pass): (Vec<_>, Vec<_>) = records.iter().partition(|(_, r)| r.check);
    share(
        "shop, date and total right",
        records.iter().filter(|r| correct(r)).count(),
        records.len(),
    );
    share(
        "  if it goes through",
        pass.iter().filter(|r| correct(r)).count(),
        pass.len(),
    );
    share(
        "  if it asks for a look",
        check.iter().filter(|r| correct(r)).count(),
        check.len(),
    );
}

/// What goes wrong in a group that the networks haven't learned from, for improving the inputs.
fn mistakes(examples: &[Example], group: u64) {
    let seen = only(examples, Part::Teach { group });
    let mut right = [0; 3];
    for example in &seen {
        let number = &example.name;
        let (record, _) = read_unchecked(&example.page);
        let agrees = example.agrees(&record);
        for (right, agrees) in right.iter_mut().zip(agrees) {
            *right += usize::from(agrees);
        }
        if !agrees[0] {
            println!(
                "{number} shop    {:?} instead of {}",
                record.shop, example.shop
            );
        }
        if !agrees[1] {
            println!(
                "{number} date    {:?} instead of {:?}",
                record.date, example.date
            );
        }
        if !agrees[2] {
            println!(
                "{number} total   {:?} instead of {:?}",
                record.total, example.total
            );
        }
    }
    let address =
        |example: &&&Example| squeeze(&read_unchecked(&example.page).0.address) == example.address;
    let addresses = seen.iter().filter(address).count();
    let first_row = |example: &&&Example| squeeze(&by_rules(&example.page).0) == example.shop;
    let first_row = seen.iter().filter(first_row).count();
    let last_total = |example: &&&Example| by_rules(&example.page).1 == example.total;
    let last_total = seen.iter().filter(last_total).count();
    println!("simple rules: shop {first_row}, total {last_total}");
    println!(
        "right: shop, date, total {right:?}, address {addresses} of {}",
        seen.len()
    );
}

fn main() -> Result<(), Box<dyn Error>> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let arguments: Vec<_> = arguments.iter().map(String::as_str).collect();
    match arguments.as_slice() {
        ["labels", data, function] => labels(&load(Path::new(data))?, function, None),
        ["labels", data, function, group] => {
            labels(&load(Path::new(data))?, function, Some(group.parse()?))
        }
        ["mistakes", data, group] => {
            mistakes(&load(Path::new(data))?, group.parse()?);
            Ok(())
        }
        ["measure", data] => {
            measure(&load(Path::new(data))?);
            Ok(())
        }
        _ => Err("usage: sroie labels <data> <function> [group] | mistakes <data> <group> | measure <data>".into()),
    }
}
