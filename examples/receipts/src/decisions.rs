//! The four decisions a network takes, and what it gets to see for each of them.

use nemalite::domain::Activation;
use nemalite::law::{Law, is};
use nemalite::{EvalCase, Feature, FeatureDecode, FeatureEncode, nematic_fn};

/// Declares a struct of numbers (with their range) and flags as the input of a nematic function.
macro_rules! input {
    ($(#[$doc:meta])* $name:ident
        numbers { $($(#[$number_doc:meta])* $number:ident: $low:literal..$high:literal,)* }
        flags { $($(#[$flag_doc:meta])* $flag:ident,)* }
    ) => {
        $(#[$doc])*
        #[derive(Clone, Copy, Debug, Default, PartialEq)]
        pub struct $name {
            $($(#[$number_doc])* pub $number: f32,)*
            $($(#[$flag_doc])* pub $flag: bool,)*
        }

        impl FeatureEncode for $name {
            const FEATURES: &'static [Feature] = &[
                $(Feature::range(stringify!($number), $low, $high),)*
                $(Feature::flag(stringify!($flag)),)*
            ];

            fn write(&self, out: &mut [f32]) {
                let values = [$(self.$number,)* $(f32::from(self.$flag),)*];
                out.copy_from_slice(&values);
            }
        }
    };
}

input! {
    /// A piece of text near the top of a receipt.
    Heading
    numbers {
        /// How many pieces stand above it.
        above: 0.0..16.0,
        /// Compared with ordinary text on the same page.
        text_size: 0.0..3.0,
        /// Share of the page's width.
        width: 0.0..1.0,
        letters: 0.0..1.0,
        digits: 0.0..1.0,
        commas: 0.0..5.0,
    }
    flags {
        /// SDN BHD, ENTERPRISE, ...
        says_company,
        /// RESTAURANT, BOOKS, HARDWARE, ...
        says_trade,
        /// JALAN, TAMAN, LOT, SELANGOR, ...
        says_place,
        has_postcode,
        /// TEL, FAX, GST, INVOICE, ...
        says_contact,
        has_date,
        /// Something above it already had a phone or tax number.
        after_contact,
        place_above,
        place_below,
        company_above,
        company_below,
    }
}

input! {
    /// An amount of money somewhere on a receipt.
    Amount
    numbers {
        /// 0 is the top of the page, 1 the bottom.
        position: 0.0..1.0,
        text_size: 0.0..3.0,
        /// Compared with the largest amount on the receipt.
        share_of_largest: 0.0..1.0,
        times_printed: 1.0..6.0,
    }
    flags {
        // What else the row says.
        says_total,
        says_subtotal,
        says_payable,
        says_rounding,
        says_inclusive,
        says_exclusive,
        says_payment,
        says_change,
        says_tax,
        says_discount,
        says_quantity,
        /// There is an amount paid and a change that differ by exactly this much.
        fits_payment,
        /// Cash, a card or change is mentioned further up.
        after_payment,
        is_zero,
    }
}

input! {
    /// How the reading of a whole receipt went.
    Reading
    numbers {
        shop_score: 0.0..1.0,
        /// Score of the best piece that isn't part of the chosen name.
        shop_runner_up: 0.0..1.0,
        /// How many pieces stand above the name.
        above_shop: 0.0..16.0,
        /// Share of digits in the name.
        shop_digits: 0.0..0.5,
        total_score: 0.0..1.0,
        /// Score of the best amount that isn't the chosen total.
        runner_up: 0.0..1.0,
        times_printed: 1.0..6.0,
        shop_pieces: 0.0..4.0,
        different_dates: 0.0..4.0,
    }
    flags {
        shop_says_company,
        /// The name ends with SDN BHD or the like, so it's probably complete.
        shop_ends_as_company,
        address_has_postcode,
        /// The last row that says "total" has the same amount.
        rule_agrees,
        total_is_largest,
    }
}

/// From 0, certainly not, to 1, certainly.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
pub struct Score(pub f32);

impl FeatureEncode for Score {
    // Labels and laws only know yes and no. The code gets to see how sure the network is.
    const FEATURES: &'static [Feature] = &[Feature::flag("yes")];

    fn write(&self, out: &mut [f32]) {
        out[0] = self.0;
    }
}

impl FeatureDecode for Score {
    const ACTIVATION: Activation = Activation::Sigmoid;

    fn read(out: &[f32]) -> Self {
        Self(out[0])
    }
}

#[nematic_fn(
    behavior = "Whether a piece of text near the top of a receipt belongs to the name of the shop \
                that issued it. Not its address, phone number, slogan or the title of the document.",
    eval_suite = [shop_names],
    always = [dates_name_nobody],
    hidden = 8
)]
pub fn names_the_shop(heading: Heading) -> Score;

#[nematic_fn(
    behavior = "Whether a piece of text near the top of a receipt belongs to the postal address of \
                the shop that issued it.",
    eval_suite = [addresses],
    always = [dates_are_no_address],
    hidden = 4
)]
pub fn part_of_address(heading: Heading) -> bool;

// docs:total
#[nematic_fn(
    behavior = "Whether an amount on a receipt is what the customer \
                had to pay in the end, after tax, discount and \
                rounding. Not the subtotal, the cash handed over or \
                the change.",
    eval_suite = [totals]
)]
pub fn looks_like_total(amount: Amount) -> Score;
// docs:end

#[nematic_fn(
    behavior = "Whether a person should check what was read from a receipt, because the shop, the \
                date or the total is likely to be wrong.",
    eval_suite = [readings],
    hidden = 2
)]
pub fn needs_a_look(reading: Reading) -> Score;

fn dates_name_nobody() -> Law<Score> {
    Law::when(is("has_date")).returns(Score(0.0))
}

fn dates_are_no_address() -> Law<bool> {
    Law::when(is("has_date")).returns(false)
}

const NAME: Heading = Heading {
    above: 0.0,
    text_size: 1.3,
    width: 0.7,
    letters: 0.95,
    digits: 0.0,
    commas: 0.0,
    says_company: true,
    says_trade: true,
    says_place: false,
    has_postcode: false,
    says_contact: false,
    has_date: false,
    after_contact: false,
    place_above: false,
    place_below: true,
    company_above: false,
    company_below: false,
};

const STREET: Heading = Heading {
    above: 2.0,
    text_size: 1.0,
    width: 0.6,
    letters: 0.7,
    digits: 0.2,
    commas: 2.0,
    says_company: false,
    says_trade: false,
    says_place: true,
    company_above: true,
    ..NAME
};

const PHONE: Heading = Heading {
    above: 5.0,
    text_size: 1.0,
    width: 0.4,
    letters: 0.3,
    digits: 0.6,
    says_company: false,
    says_trade: false,
    says_contact: true,
    place_above: true,
    place_below: false,
    ..NAME
};

pub fn shop_names() -> Vec<EvalCase<Heading, Score>> {
    vec![
        EvalCase::new(NAME, Score(1.0)),
        EvalCase::new(STREET, Score(0.0)),
        EvalCase::new(PHONE, Score(0.0)),
    ]
}

pub fn addresses() -> Vec<EvalCase<Heading, bool>> {
    vec![
        EvalCase::new(NAME, false),
        EvalCase::new(STREET, true),
        EvalCase::new(PHONE, false),
        EvalCase::new(
            Heading {
                above: 3.0,
                has_postcode: true,
                place_above: true,
                company_above: false,
                place_below: false,
                ..STREET
            },
            true,
        ),
    ]
}

pub fn totals() -> Vec<EvalCase<Amount, Score>> {
    let total = Amount {
        position: 0.7,
        text_size: 1.0,
        share_of_largest: 0.5,
        times_printed: 2.0,
        says_total: true,
        fits_payment: true,
        ..Amount::default()
    };
    let cash = Amount {
        share_of_largest: 1.0,
        times_printed: 1.0,
        says_total: false,
        says_payment: true,
        fits_payment: false,
        ..total
    };
    let change = Amount {
        says_payment: false,
        says_change: true,
        after_payment: true,
        ..cash
    };
    let item = Amount {
        position: 0.4,
        share_of_largest: 0.1,
        says_payment: false,
        ..cash
    };
    vec![
        EvalCase::new(total, Score(1.0)),
        EvalCase::new(cash, Score(0.0)),
        EvalCase::new(change, Score(0.0)),
        EvalCase::new(item, Score(0.0)),
    ]
}

pub fn readings() -> Vec<EvalCase<Reading, Score>> {
    let smooth = Reading {
        shop_score: 0.98,
        shop_runner_up: 0.02,
        above_shop: 0.0,
        shop_digits: 0.0,
        total_score: 0.98,
        runner_up: 0.02,
        times_printed: 3.0,
        shop_pieces: 1.0,
        different_dates: 1.0,
        shop_says_company: true,
        shop_ends_as_company: true,
        address_has_postcode: true,
        rule_agrees: true,
        total_is_largest: false,
    };
    vec![
        EvalCase::new(smooth, Score(0.0)),
        EvalCase::new(
            Reading {
                shop_score: 0.1,
                shop_runner_up: 0.09,
                above_shop: 8.0,
                total_score: 0.3,
                runner_up: 0.29,
                times_printed: 1.0,
                shop_says_company: false,
                shop_ends_as_company: false,
                rule_agrees: false,
                ..smooth
            },
            Score(1.0),
        ),
    ]
}
