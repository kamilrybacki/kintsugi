//! Reads two made-up receipts with the frozen weights.

use receipts::reader::{Record, read};
use receipts::scan::Page;

fn sample(text: &str) -> Record {
    read(&Page::parse(text))
}

#[test]
fn a_clean_receipt_goes_through() {
    let record = sample(include_str!("../samples/kiln.csv"));
    assert_eq!(record.shop, "GOLDEN KILN CERAMICS SDN BHD");
    assert_eq!(
        record.address,
        "NO. 12, JALAN TEMBIKAR 3, TAMAN CONTOH, 40000 SHAH ALAM, SELANGOR"
    );
    assert_eq!(record.date.unwrap().to_string(), "2026-03-14");
    // Not the subtotal, the cash or the change.
    assert_eq!(record.total, Some(15_000));
    assert!(!record.check);
}

#[test]
fn a_torn_receipt_goes_to_a_person() {
    assert!(sample(include_str!("../samples/torn.csv")).check);
}

#[test]
fn an_empty_page_goes_to_a_person() {
    assert!(sample("").check);
}
