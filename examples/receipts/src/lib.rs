//! Turns the text of a scanned receipt into a record: shop, address, date and total.
//!
//! Ordinary code does what can be written down, like finding dates or putting text into rows. Four
//! nematic functions in [`decisions`] take over where the rules would never end.

pub mod decisions;
pub mod reader;
pub mod scan;
pub mod text;
