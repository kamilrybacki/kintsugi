//! Starts with a single neuron and grows while the program runs, once more when the task changes.
//!
//! ```sh
//! cargo run --release --example growing --features online-tuning
//! ```

use std::error::Error;
use std::thread::sleep;
use std::time::Duration;

use compiler::adapters::MockTeacher;
use compiler::domain::{FeatureRow, Rng};
use nemalite::{EvalCase, Feature, FeatureEncode, nematic_fn};

/// Winter until here, then summer comes too.
const WINTER: usize = 6_000;
const READINGS: usize = 16_000;

#[derive(Clone, Copy, Debug)]
struct Room {
    /// In °C.
    temperature: f32,
    /// Relative, in percent.
    humidity: f32,
    summer: bool,
}

impl FeatureEncode for Room {
    const FEATURES: &'static [Feature] = &[
        Feature::range("temperature", 14.0, 32.0),
        Feature::range("humidity", 10.0, 90.0),
        Feature::flag("summer"),
    ];

    fn write(&self, out: &mut [f32]) {
        out.copy_from_slice(&[self.temperature, self.humidity, f32::from(self.summer)]);
    }
}

// docs:declare
#[nematic_fn(
    behavior = "True if a room feels comfortable to somebody dressed for the season. Too warm, too \
                cold, too dry and too damp all make it false.",
    eval_suite = [obvious],
    hidden = auto
)]
fn is_comfortable(room: Room) -> bool;
// docs:end

fn obvious() -> Vec<EvalCase<Room, bool>> {
    [
        (21.0, 45.0, false, true),
        (15.0, 45.0, false, false),
        (30.0, 45.0, false, false),
        (21.0, 88.0, false, false),
        (25.5, 50.0, true, true),
        (31.0, 85.0, true, false),
    ]
    .map(|(temperature, humidity, summer, expected)| {
        let room = Room {
            temperature,
            humidity,
            summer,
        };
        EvalCase::new(room, expected)
    })
    .into()
}

/// Stands in for people who press a button. The comfortable rooms are an oval on a map of
/// temperature and humidity, and it moves with the season.
fn teacher_rule(room: FeatureRow<'_>) -> bool {
    let (warm, humid) = if room.flag("summer") {
        (25.5, 50.0)
    } else {
        (21.0, 45.0)
    };
    let temperature = (room.number("temperature") - warm) / 3.0;
    let humidity = (room.number("humidity") - humid) / 22.0;
    temperature * temperature + humidity * humidity < 1.0
}

/// What the network thinks of all rooms: temperature from left to right, humidity from bottom to top.
fn map(summer: bool) -> Vec<String> {
    let row = |humidity: f32| {
        let rooms = (0..37).map(|column| Room {
            temperature: 14.0 + 0.5 * column as f32,
            humidity,
            summer,
        });
        rooms
            .map(|room| match is_comfortable::unfreeze().call(room).value {
                true => '#',
                false => '·',
            })
            .collect()
    };
    (0..11).rev().map(|i| row(10.0 + 8.0 * i as f32)).collect()
}

fn main() -> Result<(), Box<dyn Error>> {
    compiler::install(MockTeacher::new(1).with_rule("is_comfortable", teacher_rule))?;

    println!("readings  right  network");
    let mut rng = Rng::seeded(4);
    let mut shape = None;
    for reading in 0..READINGS {
        if reading == WINTER {
            println!("          from here on, summer too");
        }
        let room = Room {
            temperature: rng.between(14.0, 32.0),
            humidity: rng.between(10.0, 90.0),
            summer: reading >= WINTER && rng.unit() < 0.7,
        };
        let stats = is_comfortable::unfreeze().call(room).stats;
        if shape != Some(stats.shape) {
            shape = Some(stats.shape);
            let right = stats.agreement.unwrap_or_default() * 100.0;
            println!("{:>8}  {right:>4.0}%  {}", stats.samples, stats.shape);
        }
        // Gives the background worker time to learn.
        sleep(Duration::from_millis(1));
    }

    println!("\n{:<37}   summer", "winter");
    for (winter, summer) in map(false).iter().zip(map(true)) {
        println!("{winter}   {summer}");
    }
    Ok(())
}
