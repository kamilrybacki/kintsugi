//! Elementary functions with the same result on every platform.
//!
//! `f32::exp` and friends come from the system's math library, and those disagree in the last bits.
//! These use nothing but additions, multiplications and divisions, which IEEE 754 defines exactly.
//! That is what makes training reproducible byte for byte.

const LN_2_HIGH: f32 = 0.693_359_4;
const LN_2_LOW: f32 = -2.121_944_4e-4;

/// `e^x`, accurate to a few units in the last place.
pub fn exp(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    if x > 88.7 {
        return f32::INFINITY;
    }
    if x < -87.3 {
        return 0.0;
    }
    // x = k * ln 2 + r with |r| <= ln 2 / 2, so e^x = 2^k * e^r.
    let k = (x * std::f32::consts::LOG2_E + 0.5).floor();
    let series = series((x - k * LN_2_HIGH) - k * LN_2_LOW);
    // Two factors, because 2^k alone can leave the exponent range.
    let half = (k as i32) / 2;
    series * power_of_two(half) * power_of_two(k as i32 - half)
}

/// `e^r` for a small `r`.
#[inline(always)]
fn series(r: f32) -> f32 {
    1.0 + r
        * (1.0
            + r * (1.0 / 2.0
                + r * (1.0 / 6.0 + r * (1.0 / 24.0 + r * (1.0 / 120.0 + r * (1.0 / 720.0))))))
}

/// `ln(1 + x)` for `x` in `0..=1`.
#[inline]
pub fn ln_1p(x: f32) -> f32 {
    debug_assert!((0.0..=1.0).contains(&x));
    // ln(1 + x) = 2 * atanh(x / (2 + x)), whose argument is at most 1/3.
    let s = x / (2.0 + x);
    let s2 = s * s;
    let mut series = 0.0;
    for denominator in [15.0, 13.0, 11.0, 9.0, 7.0, 5.0, 3.0, 1.0] {
        series = series * s2 + 1.0 / denominator;
    }
    2.0 * s * series
}

/// `ln(x)` for positive, finite `x`.
pub fn ln(x: f32) -> f32 {
    debug_assert!(x > 0.0 && x.is_finite());
    // x = 2^k * m with m between 1 and 2. Tiny numbers have no such m until they are scaled up.
    let (x, scaled) = if x < f32::MIN_POSITIVE {
        (x * power_of_two(24), 24)
    } else {
        (x, 0)
    };
    let k = (x.to_bits() >> 23) as i32 - 127;
    let m = f32::from_bits(x.to_bits() & 0x007f_ffff | 0x3f80_0000);
    (k - scaled) as f32 * std::f32::consts::LN_2 + ln_1p(m - 1.0)
}

/// `1 / (1 + e^-x)`
#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + exp(-x))
}

/// [`exp`] of eight values at once. The same steps, but without a branch and without a function that rounds,
/// so that a processor can take them for several values together.
#[inline(always)]
pub fn exp_eight(x: [f32; 8]) -> [f32; 8] {
    const ROUND: f32 = 12_582_912.0;
    let mut powers = [0.0; 8];
    for i in 0..8 {
        let bounded = if x[i] > 89.0 { 89.0 } else { x[i] };
        let bounded = if bounded < -88.0 { -88.0 } else { bounded };
        let exact = bounded * std::f32::consts::LOG2_E + 0.5;
        // Floats of this size have no decimals. It rounds to the nearest one, not always down.
        let nearest = (exact + ROUND) - ROUND;
        let k = if nearest > exact {
            nearest - 1.0
        } else {
            nearest
        };
        let series = series((bounded - k * LN_2_HIGH) - k * LN_2_LOW);
        let k = (k + ROUND).to_bits() as i32 - ROUND.to_bits() as i32;
        let half = (k + ((k as u32) >> 31) as i32) >> 1;
        powers[i] = series * power_of_two(half) * power_of_two(k - half);
    }
    for i in 0..8 {
        let power = if x[i] > 88.7 {
            f32::INFINITY
        } else {
            powers[i]
        };
        powers[i] = if x[i] < -87.3 { 0.0 } else { power };
    }
    powers
}

/// [`sigmoid`] of every value, several at once.
#[inline(always)]
pub fn sigmoids(values: &mut [f32]) {
    let (groups, rest) = values.as_chunks_mut::<8>();
    for group in groups {
        *group = exp_eight(group.map(|value| -value)).map(|power| 1.0 / (1.0 + power));
    }
    for value in rest {
        *value = sigmoid(*value);
    }
}

#[inline(always)]
fn power_of_two(exponent: i32) -> f32 {
    f32::from_bits(((exponent + 127) as u32) << 23)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eight_at_once_are_the_same() {
        // One of 4,099 floats. All of them were compared once, which takes a minute.
        let every: Vec<f32> = (0..=u32::MAX).step_by(4_099).map(f32::from_bits).collect();
        let bits = |value: f32| if value.is_nan() { 0 } else { value.to_bits() };
        for values in every.as_chunks::<8>().0 {
            let together = exp_eight(*values);
            let mut sigmoids_of = *values;
            sigmoids(&mut sigmoids_of);
            for i in 0..8 {
                assert_eq!(bits(together[i]), bits(exp(values[i])), "{}", values[i]);
                assert_eq!(
                    bits(sigmoids_of[i]),
                    bits(sigmoid(values[i])),
                    "{}",
                    values[i]
                );
            }
        }
    }

    #[test]
    fn ln_undoes_exp() {
        for i in -870..=880 {
            let x = i as f32 / 10.0;
            assert!((ln(exp(x)) - x).abs() < 1e-4, "{x}");
        }
        assert_eq!(ln(1.0), 0.0);
        assert!((ln(1e-42) - 1e-42_f32.ln()).abs() < 1e-3);
    }

    #[test]
    fn close_to_the_real_thing() {
        for step in -8_700..=8_800 {
            let x = step as f32 / 100.0;
            let (ours, exact) = (f64::from(exp(x)), f64::from(x).exp());
            assert!((ours / exact - 1.0).abs() < 5e-7, "exp({x}) = {ours}");
        }
        for step in 0..=1_000 {
            let x = step as f32 / 1_000.0;
            let (ours, exact) = (f64::from(ln_1p(x)), f64::from(x).ln_1p());
            assert!((ours - exact).abs() < 2e-7, "ln_1p({x}) = {ours}");
        }
    }

    #[test]
    fn extremes_are_well_behaved() {
        assert_eq!(exp(0.0), 1.0);
        assert_eq!(exp(1e9), f32::INFINITY);
        assert_eq!(exp(-1e9), 0.0);
        assert!(exp(f32::NAN).is_nan());
        assert_eq!(sigmoid(0.0), 0.5);
        assert_eq!(sigmoid(1e9), 1.0);
        assert_eq!(sigmoid(-1e9), 0.0);
        assert!(sigmoid(f32::NAN).is_nan());
    }
}
