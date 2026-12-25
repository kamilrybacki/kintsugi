//! From a page to a record. The networks are called like any other function.

use crate::decisions::{
    Amount, Heading, Reading, looks_like_total, names_the_shop, needs_a_look, part_of_address,
};
use crate::scan::{Page, Piece};
use crate::text::{
    Date, find_amounts, find_compact_date, find_date, mentions, without_registration,
};

const COMPANY: &[&str] = &[
    "SDN",
    "BHD",
    "BND",
    "SB",
    "PLT",
    "CO",
    "COMPANY",
    "ENTERPRISE*",
    "TRADING",
    "HOLDINGS",
    "GROUP",
];

/// What a receipt says.
#[derive(Clone, Debug, PartialEq)]
pub struct Record {
    pub shop: String,
    pub address: String,
    pub date: Option<Date>,
    /// In cents.
    pub total: Option<u32>,
    /// A person should have a look before anybody relies on this.
    pub check: bool,
}

/// Letting a mistake through is worse than one look too many, so a person gets to see a receipt long before
/// the network thinks it more likely wrong than right.
const DOUBT: f32 = 0.1;

// docs:read
pub fn read(page: &Page) -> Record {
    let (record, reading) = read_unchecked(page);
    // What can be written down stays code, whatever the network thinks.
    let incomplete = record.date.is_none() || record.total.is_none();
    Record {
        check: incomplete || needs_a_look(reading).0 > DOUBT,
        ..record
    }
}
// docs:end

/// Everything but the last decision, together with what it depends on.
pub fn read_unchecked(page: &Page) -> (Record, Reading) {
    let headings = headings(page);
    let join = |chosen: &[&(&Piece, Heading)]| {
        let texts: Vec<_> = chosen
            .iter()
            .map(|(piece, _)| piece.text.as_str())
            .collect();
        texts.join(" ")
    };
    let scores: Vec<_> = (headings.iter())
        .map(|(_, heading)| names_the_shop(*heading).0)
        .collect();
    let best = (0..scores.len()).max_by(|&a, &b| scores[a].total_cmp(&scores[b]));
    // Long names take up two pieces.
    let named = |at: usize| {
        best.is_some_and(|best| at == best || (at.abs_diff(best) == 1 && scores[at] > 0.5))
    };
    let shop_score = best.map_or(0.0, |best| scores[best]);
    let shop_runner_up = (scores.iter().enumerate())
        .filter(|&(at, _)| !named(at))
        .map(|(_, &score)| score)
        .fold(0.0, f32::max);
    let above_shop = best.unwrap_or(0) as f32;
    let shop: Vec<_> = (headings.iter().enumerate())
        .filter(|&(at, _)| named(at))
        .map(|(_, heading)| heading)
        .collect();
    let address: Vec<_> = (headings.iter().enumerate())
        .filter(|&(at, (_, heading))| !named(at) && part_of_address(*heading))
        .map(|(_, heading)| heading)
        .collect();

    let rows: Vec<_> = page.rows.iter().map(|row| row.text()).collect();
    let mut dates: Vec<_> = rows.iter().filter_map(|text| find_date(text)).collect();
    // `06-04-03` may be a number, `06-04-2003` is hardly anything but a date.
    let in_full = |date: &&Date| {
        rows.iter()
            .any(|text| text.contains(&date.year.to_string()))
    };
    let mut date = dates.iter().find(in_full).or(dates.first()).copied();
    if date.is_none() {
        date = rows.iter().find_map(|text| find_compact_date(text));
    }
    dates.sort_unstable();
    dates.dedup();

    // docs:choose
    let scored: Vec<_> = (amounts(page).into_iter())
        .map(|(cents, amount)| (cents, amount, looks_like_total(amount).0))
        .collect();
    let best = (scored.iter()).max_by(|a, b| a.2.total_cmp(&b.2));
    // docs:end
    let runner_up = (scored.iter())
        .filter(|(cents, ..)| best.is_some_and(|best| best.0 != *cents))
        .map(|&(.., score)| score)
        .fold(0.0, f32::max);

    let name = without_registration(&join(&shop));
    let words: Vec<_> = name.split_whitespace().collect();
    let digits = name.chars().filter(char::is_ascii_digit).count() as f32;

    let reading = Reading {
        shop_score,
        shop_runner_up,
        above_shop,
        shop_digits: tidy(digits / name.chars().count().max(1) as f32),
        total_score: best.map_or(0.0, |best| best.2),
        runner_up,
        times_printed: best.map_or(1.0, |best| best.1.times_printed),
        shop_pieces: shop.len() as f32,
        different_dates: dates.len() as f32,
        shop_says_company: shop.iter().any(|(_, heading)| heading.says_company),
        shop_ends_as_company: words
            .last()
            .is_some_and(|word| mentions(word, COMPANY) || word.contains("S/B")),
        address_has_postcode: address.iter().any(|(_, heading)| heading.has_postcode),
        rule_agrees: best.is_some_and(|best| last_total(page) == Some(best.0)),
        total_is_largest: best.is_some_and(|best| best.1.share_of_largest >= 1.0),
    };
    let record = Record {
        shop: name,
        address: join(&address),
        date,
        total: best.map(|best| best.0),
        check: false,
    };
    (record, reading)
}

/// The amount in the last row that says "total", which is the simplest rule there is. It's often wrong,
/// but it rarely agrees with the network by accident.
pub fn last_total(page: &Page) -> Option<u32> {
    const OTHER: &[&str] = &["SUB", "QTY", "GST", "TAX", "DISC*", "EXCL*", "ITEM*"];

    (page.rows.iter().map(|row| row.text()))
        .filter(|text| mentions(text, &["TOTAL"]) && !mentions(text, OTHER))
        .filter_map(|text| find_amounts(&text).last().copied())
        .next_back()
}

/// The top of the page, where receipts introduce themselves.
pub fn headings(page: &Page) -> Vec<(&Piece, Heading)> {
    const TRADE: &[&str] = &[
        "RESTAURANT",
        "RESTORAN",
        "MART",
        "MARKET*",
        "HARDWARE",
        "STATIONER*",
        "BOOK*",
        "CAFE",
        "KOPITIAM",
        "FOOD*",
        "BAKER*",
        "SHOP",
        "STORE*",
        "PHARMACY",
        "FARMASI",
        "PIZZA",
        "COFFEE",
        "SERVICE*",
        "STATION",
    ];
    const PLACE: &[&str] = &[
        "JALAN",
        "JLN",
        "TAMAN",
        "TMN",
        "LOT",
        "LORONG",
        "KAMPUNG",
        "KG",
        "BANDAR",
        "SEKSYEN",
        "SECTION",
        "PERSIARAN",
        "LEBUH*",
        "KAWASAN",
        "PERINDUSTRIAN",
        "FLOOR",
        "LEVEL",
        "BLOCK",
        "BLOK",
        "PLAZA",
        "MALL",
        "SELANGOR",
        "JOHOR",
        "KUALA",
        "LUMPUR",
        "PETALING",
        "SHAH",
        "ALAM",
        "KLANG",
        "PUCHONG",
        "SUBANG",
        "BATU",
        "PENANG",
        "PERAK",
        "MELAKA",
        "WILAYAH",
        "MALAYSIA",
        "SUNGAI",
        "BUKIT",
        "SERI",
        "SETAPAK",
        "KEPONG",
        "SEMBILAN",
        "PUTRA",
        "PJS*",
        "SS*",
        "SERDANG",
        "BALAKONG",
        "DARUL",
    ];
    const CONTACT: &[&str] = &[
        "TEL*", "FAX", "PHONE", "GST*", "SST", "REG*", "ROC", "ID", "INVOICE", "RECEIPT", "WWW",
        "COM", "EMAIL", "HOTLINE", "CASHIER", "CASH", "TAX", "BILL", "TABLE", "DATE", "TIME",
        "MEMBER", "DOC*", "NOTE", "HOURS", "WELCOME", "THANK", "TQ", "ORDER", "SLIP", "USER",
        "COUNTER", "POS",
    ];

    let pieces: Vec<_> = page.rows.iter().flat_map(|row| &row.0).take(17).collect();
    let says = |at: Option<usize>, words| {
        at.and_then(|at| pieces.get(at))
            .is_some_and(|piece| mentions(&piece.text, words))
    };
    let mut after_contact = false;
    (pieces.iter().enumerate())
        .take(16)
        .map(|(at, &piece)| {
            let text = &piece.text;
            let count = |kind: fn(&char) -> bool| text.chars().filter(kind).count() as f32;
            let length = text.chars().count().max(1) as f32;
            let says_contact = mentions(text, CONTACT);
            let heading = Heading {
                above: at as f32,
                text_size: tidy(piece.height() / page.text_height),
                width: tidy((piece.right - piece.left) / (page.right - page.left).max(1.0)),
                letters: tidy(count(|c| c.is_alphabetic()) / length),
                digits: tidy(count(char::is_ascii_digit) / length),
                commas: count(|&c| c == ','),
                says_company: mentions(text, COMPANY) || text.contains("S/B"),
                says_trade: mentions(text, TRADE),
                says_place: mentions(text, PLACE),
                has_postcode: (text.split(|c: char| !c.is_ascii_digit()))
                    .any(|part| part.len() == 5),
                says_contact,
                has_date: find_date(text).is_some(),
                after_contact,
                place_above: says(at.checked_sub(1), PLACE),
                place_below: says(Some(at + 1), PLACE),
                company_above: says(at.checked_sub(1), COMPANY),
                company_below: says(Some(at + 1), COMPANY),
            };
            after_contact |= says_contact;
            (piece, heading)
        })
        .collect()
}

/// Every amount on the page, in cents.
pub fn amounts(page: &Page) -> Vec<(u32, Amount)> {
    const PAYMENT: &[&str] = &[
        "CASH", "VISA", "MASTER*", "CARD", "TENDER*", "PAID", "PAYMENT", "CREDIT", "DEBIT", "AMEX",
        "RECEIVED",
    ];
    const CHANGE: &[&str] = &["CHANGE", "BALANCE", "BAKI", "CHG"];

    let rows: Vec<_> = (page.rows.iter())
        .map(|row| (row, row.text(), find_amounts(&row.text())))
        .collect();
    let all: Vec<u32> = rows.iter().flat_map(|(.., found)| found.clone()).collect();
    let largest = all.iter().copied().max().unwrap_or(0).max(1);
    let with = |words: &[&str]| -> Vec<u32> {
        (rows.iter())
            .filter(|(_, text, _)| mentions(text, words))
            .flat_map(|(.., found)| found.clone())
            .collect()
    };
    let (paid, change) = (with(PAYMENT), with(CHANGE));

    let mut after_payment = false;
    let mut amounts = Vec::new();
    for (row, text, found) in &rows {
        let says = |words: &[&str]| mentions(text, words);
        let subtotal = says(&["SUB", "SUBTOTAL"]);
        let size = row.0.iter().map(Piece::height).fold(0.0, f32::max);
        for &cents in found {
            let amount = Amount {
                position: tidy((row.0[0].middle() - page.top) / (page.bottom - page.top).max(1.0)),
                text_size: tidy(size / page.text_height),
                share_of_largest: tidy(cents as f32 / largest as f32),
                times_printed: all.iter().filter(|&&other| other == cents).count() as f32,
                says_total: says(&["TOTAL", "TOTAL*", "TTL", "JUMLAH"]),
                says_subtotal: subtotal,
                says_payable: says(&[
                    "PAYABLE", "NETT", "NET", "DUE", "GRAND", "FINAL", "AMOUNT", "AMT",
                ]),
                says_rounding: says(&["ROUND*", "ROUNDING", "ADJ*"]),
                says_inclusive: says(&["INCL*", "INC", "AFTER", "WITH"]),
                says_exclusive: says(&["EXCL*", "EXC", "BEFORE", "WITHOUT"]),
                says_payment: says(PAYMENT),
                says_change: says(CHANGE),
                says_tax: says(&["GST", "TAX", "SST", "SR", "ZRL", "VAT"]),
                says_discount: says(&["DISC*", "SAV*", "LESS", "PROMO*"]),
                says_quantity: says(&["QTY", "ITEM*", "PCS", "QUANTITY", "UNIT"]),
                fits_payment: (paid.iter()).any(|&paid| {
                    paid != cents
                        && paid
                            .checked_sub(cents)
                            .is_some_and(|rest| change.contains(&rest))
                }),
                after_payment,
                is_zero: cents == 0,
            };
            amounts.push((cents, amount));
        }
        after_payment |= says(PAYMENT) || says(CHANGE);
    }
    amounts
}

/// Two decimals are plenty, and they keep the recorded labels readable.
fn tidy(value: f32) -> f32 {
    (value * 100.0).round() / 100.0
}
