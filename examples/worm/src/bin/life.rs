//! What happens to worms. `teach.sh` calls all of this in the right order.
//!
//! `life labels fed` and `life labels starved` print what a worm learns from. `life measure` counts how much salt worms find, and
//! `life picture` draws the way of two of them.

use std::collections::HashSet;

use worm::dish::{Chance, Dish, HOUR, RADIUS, Sensed, Worm};
use worm::{turn_when_fed, turn_when_starved};

/// Worms that nobody has taught anything turn around every now and then.
const RESTLESS: f32 = 0.15;

// docs:experience
/// Lets worms crawl about and prints what they sensed and whether they had better turned around: half a minute later, there was
/// less to eat.
fn labels(food_is_where_the_salt_is: bool) {
    println!("salt,change,touched,=value");
    let (mut chance, mut seen) = (Chance(1), HashSet::new());
    for _ in 0..40 {
        let dish = Dish::random(&mut chance);
        let mut worm = Worm::new(&dish, &mut chance);
        for _ in 0..25 {
            let before = worm.sensed;
            for _ in 0..6 {
                worm.crawl(&dish, false, &mut chance);
            }
            let less_salt = worm.sensed.salt < before.salt;
            let regret = before.touched || less_salt == food_is_where_the_salt_is;
            // Adding zero turns -0 into 0.
            let change = (100.0 * before.change).round() / 100.0 + 0.0;
            let sensed = format!("{:.1},{change},{}", before.salt, u8::from(before.touched));
            // Where there is no salt, everything feels the same. Once is enough.
            if seen.insert(sensed.clone()) {
                println!("{sensed},{}", u8::from(regret));
            }
            let turn = before.touched || chance.unit() < RESTLESS;
            worm.crawl(&dish, turn, &mut chance);
        }
    }
}
// docs:end

type Decide<'a> = &'a dyn Fn(Sensed, &mut Chance) -> bool;

/// Mean saltiness during an hour, for 2000 worms on plates that nobody has seen before.
fn measure() {
    let ways: [(&str, Decide); 6] = [
        ("never taught", &|_, chance| chance.unit() < RESTLESS),
        ("if change < 0", &|sensed, _| {
            sensed.touched || sensed.change < 0.0
        }),
        ("fed near salt", &|sensed, _| turn_when_fed(sensed)),
        ("never taught", &|_, chance| chance.unit() < RESTLESS),
        ("if change > 0", &|sensed, _| {
            sensed.touched || sensed.change > 0.0
        }),
        ("starved near salt", &|sensed, _| turn_when_starved(sensed)),
    ];
    for (name, decide) in ways {
        let (mut chance, mut salt, mut turns, mut near) = (Chance(99), 0.0, 0, 0);
        for _ in 0..2000 {
            let dish = Dish::random(&mut chance);
            let mut worm = Worm::new(&dish, &mut chance);
            for _ in 0..HOUR {
                let turn = decide(worm.sensed, &mut chance);
                turns += usize::from(turn);
                worm.crawl(&dish, turn, &mut chance);
                salt += f64::from(worm.sensed.salt);
                near += usize::from(worm.sensed.salt > 50.0);
            }
        }
        let all = (2000 * HOUR) as f64;
        println!(
            "{name:<20} salt {:5.1}  above 50 {:5.1}%  turns {:4.1}%",
            salt / all,
            100.0 * near as f64 / all,
            100.0 * turns as f64 / all
        );
    }
}

/// The way of one worm during an hour, starting at the same place on the same plate every time.
fn way(turn_around: fn(Sensed) -> bool) -> (Dish, Vec<[f32; 2]>) {
    let mut chance = Chance(PLATE);
    let dish = Dish::random(&mut chance);
    let mut worm = Worm::new(&dish, &mut chance);
    let mut way = vec![worm.place];
    for _ in 0..HOUR {
        worm.crawl(&dish, turn_around(worm.sensed), &mut chance);
        way.push(worm.place);
    }
    (dish, way)
}

/// A plate where the worm doesn't start in the salt.
const PLATE: u64 = 7;

fn picture() {
    let circle = |[x, y]: [f32; 2], radius: f32, class: &str| {
        println!(r#"<circle class="{class}" cx="{x:.1}" cy="{y:.1}" r="{radius:.1}"/>"#)
    };
    println!(
        r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="-47 -47 194 94" role="img" aria-label="Two worms on the same plate for an hour. The one that has found food in salt before crawls to the salt and stays there. The one that has starved in salt leaves it and crawls everywhere else."><style>svg{{--ink:#000;--soft:#8a8a8a;--mark:#b88a1e}}@media(prefers-color-scheme:dark){{svg{{--ink:#fff;--soft:#777;--mark:#d8b04a}}}}circle,path{{fill:none;stroke:var(--ink);stroke-width:.35;stroke-linejoin:round;stroke-linecap:round}}.salt{{stroke:var(--soft);stroke-width:.2;stroke-dasharray:.2 .9}}.crumb{{stroke-width:.25}}.start{{fill:var(--ink);stroke:none}}.worm{{stroke:var(--mark);stroke-width:1.6}}</style><clipPath id="plate"><circle r="{RADIUS}"/></clipPath>"#
    );
    for (offset, turn_around) in [
        (0, turn_when_fed as fn(Sensed) -> bool),
        (100, turn_when_starved),
    ] {
        let (dish, way) = way(turn_around);
        println!(r#"<g transform="translate({offset} 0)">"#);
        circle([0.0, 0.0], RADIUS, "plate");
        // Where there are 90, 70, 50, 30 and 10 millimoles per litre.
        println!(r#"<g clip-path="url(#plate)">"#);
        for share in [0.9_f32, 0.7, 0.5, 0.3, 0.1] {
            circle(dish.salt, 16.0 * (-2.0 * share.ln()).sqrt(), "salt");
        }
        println!("</g>");
        dish.crumbs
            .iter()
            .for_each(|(place, size)| circle(*place, *size, "crumb"));
        circle(way[0], 1.1, "start");
        let line = |points: &[[f32; 2]]| {
            points
                .iter()
                .map(|[x, y]| format!("{x:.1} {y:.1}"))
                .collect::<Vec<_>>()
                .join("L")
        };
        println!(
            r#"<path d="M{}"/><path class="worm" d="M{}"/></g>"#,
            line(&way),
            line(&way[way.len() - 5..])
        );
    }
    println!("</svg>");
}

fn main() {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    match arguments.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["labels", life @ ("fed" | "starved")] => labels(life == "fed"),
        ["measure"] => measure(),
        ["picture"] => picture(),
        _ => eprintln!("life labels fed|starved, life measure, life picture"),
    }
}
