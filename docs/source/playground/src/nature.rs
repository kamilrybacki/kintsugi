//! What water really does, to measure it on the page. The networks never see these formulas.

use crate::{Phase, Water};

/// Where ice, water and vapour can exist side by side: in kelvin and in millibar.
const TRIPLE: (f64, f64) = (273.16, 6.11657);
const CRITICAL: (f64, f64) = (647.096, 220_640.0);

/// The pressure in millibar below which nothing but vapour is left at this temperature, after the
/// equations of the International Association for the Properties of Water and Steam (R6-95 and
/// R14-08).
pub fn vapour_pressure(celsius: f32) -> f32 {
    let kelvin = f64::from(celsius) + 273.15;
    let sum = |terms: &[(f64, f64)], x: f64| -> f64 {
        terms
            .iter()
            .map(|&(factor, power)| factor * x.powf(power))
            .sum()
    };
    let pressure = if kelvin < TRIPLE.0 {
        let share = kelvin / TRIPLE.0;
        let over_ice = [
            (-21.214_400_6, 0.003_333_333_33),
            (27.320_381_9, 1.206_666_67),
            (-6.105_981_30, 1.703_333_33),
        ];
        TRIPLE.1 * (sum(&over_ice, share) / share).exp()
    } else {
        let over_water = [
            (-7.859_517_83, 1.0),
            (1.844_082_59, 1.5),
            (-11.786_649_7, 3.0),
            (22.680_741_1, 3.5),
            (-15.961_871_9, 4.0),
            (1.801_225_02, 7.5),
        ];
        CRITICAL.1 * (sum(&over_water, 1.0 - kelvin / CRITICAL.0) * CRITICAL.0 / kelvin).exp()
    };
    pressure as f32
}

/// Up to 10 bar, pressure lowers the melting point by less than a tenth of a degree. The map
/// couldn't show that.
pub fn measure(water: Water) -> Phase {
    if water.pressure <= vapour_pressure(water.temperature) {
        Phase::Gas
    } else if water.temperature < 0.01 {
        Phase::Solid
    } else {
        Phase::Liquid
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The values that the two releases give for checking a program.
    #[test]
    fn it_agrees_with_the_published_values() {
        for (kelvin, pascal) in [
            (230.0, 8.947_35),
            (300.0, 3_536.589_41),
            (373.15, 101_418.0),
        ] {
            let ours = f64::from(vapour_pressure(kelvin - 273.15)) * 100.0;
            assert!(
                (ours / pascal - 1.0).abs() < 1e-4,
                "{ours} Pa at {kelvin} K"
            );
        }
    }

    #[test]
    fn the_law_holds_in_nature() {
        for step in 0..=1500 {
            let water = Water {
                temperature: 0.01 + step as f32 / 10.0,
                pressure: 10_f32.powf(0.785),
            };
            assert_eq!(measure(water), Phase::Gas, "{water:?}");
        }
    }
}
