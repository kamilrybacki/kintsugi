use worm::dish::{Chance, Dish, HOUR, Sensed, Worm};
use worm::{turn_when_fed, turn_when_starved};

/// Mean saltiness during an hour, for 50 worms.
fn salt(turn_around: fn(Sensed) -> bool) -> f32 {
    let (mut chance, mut sum) = (Chance(3), 0.0);
    for _ in 0..50 {
        let dish = Dish::random(&mut chance);
        let mut worm = Worm::new(&dish, &mut chance);
        for _ in 0..HOUR {
            worm.crawl(&dish, turn_around(worm.sensed), &mut chance);
            sum += worm.sensed.salt;
        }
    }
    sum / (50 * HOUR) as f32
}

#[test]
fn what_a_worm_has_lived_through_decides_where_it_goes() {
    assert!(salt(turn_when_fed) > 80.0);
    assert!(salt(turn_when_starved) < 5.0);
}

#[test]
fn a_touch_turns_it_around_whatever_it_has_learned() {
    for salt in 0..=100 {
        for change in -50..=50 {
            let sensed = Sensed {
                salt: salt as f32,
                change: change as f32 / 10.0,
                touched: true,
            };
            assert!(
                turn_when_fed(sensed) && turn_when_starved(sensed),
                "{sensed:?}"
            );
        }
    }
}
