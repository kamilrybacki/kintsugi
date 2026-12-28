//! Watch both worms for an hour: `cargo run --release -p worm`

use worm::dish::{Chance, Dish, HOUR, RADIUS, Sensed, Worm};
use worm::{turn_when_fed, turn_when_starved};

const WIDTH: usize = 46;
const HEIGHT: usize = 23;

fn plate(turn_around: fn(Sensed) -> bool) -> Vec<String> {
    let mut chance = Chance(7);
    let dish = Dish::random(&mut chance);
    let mut worm = Worm::new(&dish, &mut chance);
    let cell = |[x, y]: [f32; 2]| {
        let part =
            |value: f32, cells: usize| ((value / RADIUS + 1.0) / 2.0 * cells as f32) as usize;
        (
            part(y, HEIGHT).min(HEIGHT - 1),
            part(x, WIDTH).min(WIDTH - 1),
        )
    };
    let mut picture = vec![vec![' '; WIDTH]; HEIGHT];
    for (row, line) in picture.iter_mut().enumerate() {
        for (column, letter) in line.iter_mut().enumerate() {
            let middle =
                |at: usize, cells: usize| ((at as f32 + 0.5) / cells as f32 * 2.0 - 1.0) * RADIUS;
            let place = [middle(column, WIDTH), middle(row, HEIGHT)];
            if place[0].hypot(place[1]) < RADIUS {
                *letter = if dish.salt_at(place) > 50.0 { ':' } else { '.' };
            }
        }
    }
    for _ in 0..HOUR {
        let (row, column) = cell(worm.place);
        picture[row][column] = '#';
        worm.crawl(&dish, turn_around(worm.sensed), &mut chance);
    }
    let (row, column) = cell(worm.place);
    picture[row][column] = '@';
    picture
        .into_iter()
        .map(|line| line.into_iter().collect())
        .collect()
}

fn main() {
    println!(
        "An hour on the same plate. There is more salt where the plate is ':', and '@' is the worm.\n"
    );
    println!(
        "{:<WIDTH$}   it has starved in salt",
        "it has found food in salt"
    );
    for (fed, starved) in plate(turn_when_fed).iter().zip(plate(turn_when_starved)) {
        println!("{fed}   {starved}");
    }
}
