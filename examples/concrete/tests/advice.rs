use concrete::mix::{Advice, Mix, advice};

const RICH: Mix = Mix {
    cement: 425.0,
    slag: 0.0,
    fly_ash: 0.0,
    water: 160.0,
    superplasticizer: 9.0,
    gravel: 1000.0,
    sand: 800.0,
    days: 28.0,
};

#[test]
fn a_rich_mix_is_strong_after_a_month_but_never_after_two_days() {
    assert_eq!(advice(RICH), Advice::Strong);
    assert_eq!(advice(Mix { days: 2.0, ..RICH }), Advice::Weak);
}

#[test]
fn a_thin_young_mix_is_weak() {
    let thin = Mix {
        cement: 160.0,
        water: 200.0,
        days: 3.0,
        ..RICH
    };
    assert_eq!(advice(thin), Advice::Weak);
}
