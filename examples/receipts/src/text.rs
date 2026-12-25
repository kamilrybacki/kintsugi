//! Finds dates and amounts. Their formats can be written down, so this is ordinary code.

use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Date {
    pub year: u16,
    pub month: u8,
    pub day: u8,
}

impl fmt::Display for Date {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}-{:02}-{:02}", self.year, self.month, self.day)
    }
}

impl Date {
    fn new(year: u32, month: u32, day: u32) -> Option<Self> {
        let year = if year < 100 { 2000 + year } else { year };
        let days = match month {
            2 => 29,
            4 | 6 | 9 | 11 => 30,
            _ => 31,
        };
        let valid = (2000..2050).contains(&year) && (1..=12).contains(&month);
        (valid && (1..=days).contains(&day)).then_some(Self {
            year: year as u16,
            month: month as u8,
            day: day as u8,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Token {
    Number { value: u32, digits: usize },
    Month(u32),
    Separator,
    Gap,
    Other,
}

/// The first date in the text. Knows `25/12/2018`, `25-12-18`, `2018.12.25`, `25 DEC 2018` and
/// `DEC 25, 2018`.
pub fn find_date(text: &str) -> Option<Date> {
    use Token::{Month, Number, Separator};

    let tokens = tokens(text);
    // `NO03-04-06` and `9-03-04-06` aren't dates.
    let stands_alone = |start: usize| start == 0 || tokens[start - 1] == Token::Gap;
    (0..tokens.len()).find_map(|start| match tokens[start..] {
        [
            Number {
                value: a,
                digits: a_digits,
            },
            Separator,
            Number {
                value: b,
                digits: 1..=2,
            },
            Separator,
            Number {
                value: c,
                digits: c_digits,
            },
            ..,
        ] if stands_alone(start) => match (a_digits, c_digits) {
            (4, 1..=2) => Date::new(a, b, c),
            (1..=2, 2 | 4) => Date::new(c, b, a),
            _ => None,
        },
        [
            Number {
                value: day,
                digits: 1..=2,
            },
            Month(month),
            Number {
                value: year,
                digits: 2 | 4,
            },
            ..,
        ]
        | [
            Month(month),
            Number {
                value: day,
                digits: 1..=2,
            },
            Number {
                value: year,
                digits: 4,
            },
            ..,
        ] => Date::new(year, month, day),
        _ => None,
    })
}

/// The first date like `20181225`. Many other numbers look like that, so this is only a last resort.
pub fn find_compact_date(text: &str) -> Option<Date> {
    tokens(text).into_iter().find_map(|token| match token {
        Token::Number { value, digits: 8 } => {
            Date::new(value / 10_000, value / 100 % 100, value % 100)
        }
        _ => None,
    })
}

fn tokens(text: &str) -> Vec<Token> {
    const MONTHS: &str = "JANFEBMARAPRMAYJUNJULAUGSEPOCTNOVDEC";

    let mut tokens = Vec::new();
    let mut rest = text;
    while let Some(first) = rest.chars().next() {
        let same = |c: char| {
            (first.is_ascii_digit() && c.is_ascii_digit())
                || (first.is_alphabetic() && c.is_alphabetic())
        };
        let end = rest.find(|c| !same(c)).unwrap_or(rest.len());
        let word = &rest[..end.max(first.len_utf8())];
        rest = &rest[word.len()..];
        tokens.push(if first.is_ascii_digit() {
            Token::Number {
                value: word.parse().unwrap_or(u32::MAX),
                digits: word.len(),
            }
        } else if first.is_alphabetic() {
            let short = word.get(..3).unwrap_or("").to_uppercase();
            match MONTHS.find(&short) {
                Some(at) if short.len() == 3 && at % 3 == 0 => Token::Month(at as u32 / 3 + 1),
                _ => Token::Other,
            }
        } else if matches!(first, '/' | '-' | '.') {
            Token::Separator
        } else {
            Token::Gap
        });
    }
    // Around the name of a month, separators mean nothing: `25-DEC-2018`.
    let months: Vec<_> = (0..tokens.len())
        .filter(|&i| matches!(tokens[i], Token::Month(_)))
        .collect();
    let mut index = 0;
    tokens.retain(|&token| {
        let near = months.iter().any(|&month| month.abs_diff(index) <= 4);
        index += 1;
        !(near && matches!(token, Token::Separator | Token::Gap))
    });
    tokens
}

/// All amounts in the text, in cents: `9.00`, `RM1,234.50`. Percentages and longer decimals aren't amounts.
pub fn find_amounts(text: &str) -> Vec<u32> {
    let bytes = text.as_bytes();
    let digit = |at: usize| bytes.get(at).is_some_and(u8::is_ascii_digit);
    let mut amounts = Vec::new();
    for dot in (0..bytes.len()).filter(|&at| bytes[at] == b'.') {
        let whole = digit(dot + 1) && digit(dot + 2) && !digit(dot + 3);
        if !whole || text[dot + 3..].trim_start().starts_with('%') {
            continue;
        }
        let start = (0..dot)
            .rev()
            .take_while(|&at| digit(at) || (bytes[at] == b',' && digit(at + 1)))
            .last();
        let Some(start) = start else { continue };
        let digits: String = text[start..dot + 3]
            .chars()
            .filter(char::is_ascii_digit)
            .collect();
        amounts.extend(digits.parse::<u32>().ok());
    }
    amounts
}

/// Whether the text contains one of the words. `word` has to stand alone, `word*` may go on.
pub fn mentions(text: &str, words: &[&str]) -> bool {
    text.to_uppercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|word| !word.is_empty())
        .any(|found| {
            words.iter().any(|word| match word.strip_suffix('*') {
                Some(start) => found.starts_with(start),
                None => found == *word,
            })
        })
}

/// Removes registration numbers: `KILN SDN BHD (139386 X)` becomes `KILN SDN BHD`.
pub fn without_registration(text: &str) -> String {
    let mut kept = String::new();
    let mut rest = text;
    while let Some(open) = rest.find('(') {
        let end = rest[open..]
            .find(')')
            .map_or(rest.len(), |close| open + close + 1);
        let digits = rest[open..end].chars().filter(char::is_ascii_digit).count();
        kept.push_str(&rest[..if digits >= 4 { open } else { end }]);
        rest = &rest[end..];
    }
    kept.push_str(rest);
    kept.trim().to_owned()
}

/// Letters and digits only, for comparing texts that differ in spaces and punctuation.
pub fn squeeze(text: &str) -> String {
    text.chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(char::to_uppercase)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dates_in_every_known_format() {
        for text in [
            "DATE: 25/12/2018 8:13:39 PM",
            "25-12-18",
            "REG #19- 25/12/2018",
            "2018-12-25 10:00",
            "25 DEC 2018",
            "25-Dec-2018",
            "25DEC18",
            "Tue, December 25, 2018",
        ] {
            let date = find_date(text).map(|date| date.to_string());
            assert_eq!(date.as_deref(), Some("2018-12-25"), "{text}");
        }
        for text in [
            "TEL 07-355 2616",
            "31/13/2018",
            "31-02-12",
            "HD03-04-06",
            "9556939040116",
            "1.50",
        ] {
            assert_eq!(find_date(text), None, "{text}");
        }
        let compact = find_compact_date("NO 20181225").map(|date| date.to_string());
        assert_eq!(compact.as_deref(), Some("2018-12-25"));
    }

    #[test]
    fn amounts_but_no_percentages() {
        assert_eq!(find_amounts("TOTAL RM1,234.50 9.00"), [123_450, 900]);
        assert_eq!(find_amounts("GST 6.00% 1.125 TEL 03.4"), []);
    }

    #[test]
    fn registration_numbers_are_not_part_of_a_name() {
        for (text, name) in [
            ("KILN (KL) SDN BHD (139386 X)", "KILN (KL) SDN BHD"),
            ("KILN (CO. NO. 113825-W", "KILN"),
            ("KILN", "KILN"),
        ] {
            assert_eq!(without_registration(text), name);
        }
    }

    #[test]
    fn words_stand_alone() {
        assert!(mentions("Total(RM)", &["TOTAL"]));
        assert!(!mentions("SUBTOTAL", &["TOTAL"]));
        assert!(mentions("ROUNDING ADJ", &["ROUND*"]));
    }
}
