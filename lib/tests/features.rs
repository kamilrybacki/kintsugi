//! What `#[derive(Features)]` generates.

use nemalite::domain::Activation;
use nemalite::encoding::natural;
use nemalite::law::{Law, is};
use nemalite::{Feature, FeatureDecode, FeatureEncode, Features};

#[derive(Clone, Copy, Debug, Features, PartialEq)]
enum Plan {
    Free,
    TeamOfTen,
    r#Enterprise,
}

#[derive(Features)]
struct Position {
    #[range(-90.0..=90.0)]
    latitude: f64,
    #[unscaled]
    drift: f32,
}

#[derive(Features)]
struct Ticket {
    #[range(0..=10_000)]
    affected_users: u32,
    plan: Plan,
    r#type: bool,
    position: Position,
}

#[derive(Debug, Features, PartialEq)]
struct Triage {
    urgent: bool,
    needs_a_person: bool,
}

#[derive(Debug, Features, PartialEq)]
struct Forecast {
    #[range(-40.0..=60.0)]
    celsius: f32,
    #[range(0.0..=100.0)]
    humidity: f32,
}

#[test]
fn fields_become_features_in_order() {
    assert_eq!(
        Ticket::FEATURES,
        [
            Feature::range("affected_users", 0.0, 10_000.0),
            Feature::flag("free"),
            Feature::flag("team_of_ten"),
            Feature::flag("enterprise"),
            Feature::flag("type"),
            Feature::range("latitude", -90.0, 90.0),
            Feature::real("drift"),
        ]
    );
    let ticket = Ticket {
        affected_users: 250,
        plan: Plan::TeamOfTen,
        r#type: true,
        position: Position {
            latitude: 54.5,
            drift: -0.25,
        },
    };
    assert_eq!(natural(&ticket), [250.0, 0.0, 1.0, 0.0, 1.0, 54.5, -0.25]);
}

#[test]
fn options_are_answers() {
    assert_eq!(Plan::ACTIVATION, Activation::Sigmoid);
    for plan in [Plan::Free, Plan::TeamOfTen, Plan::Enterprise] {
        assert_eq!(Plan::read(&natural(&plan)), plan);
    }
    assert_eq!(Plan::read(&[0.1, 0.3, 0.2]), Plan::TeamOfTen);
    let _: Law<Plan> = Law::when(is("type")).returns(Plan::Enterprise);
}

#[test]
fn several_answers_fit_into_one_network() {
    assert_eq!(Triage::ACTIVATION, Activation::Sigmoid);
    let triage = Triage {
        urgent: false,
        needs_a_person: true,
    };
    assert_eq!(Triage::read(&[0.2, 0.9]), triage);
    assert_eq!(Forecast::ACTIVATION, Activation::Identity);
    let forecast = Forecast {
        celsius: 21.5,
        humidity: 40.0,
    };
    assert_eq!(Forecast::read(&natural(&forecast)), forecast);
}
