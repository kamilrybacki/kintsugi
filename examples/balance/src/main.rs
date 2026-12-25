//! Balances a pole in the terminal: `cargo run --release -p balance`

use std::thread::sleep;
use std::time::Duration;

use balance::cart::{Cart, RATE, TRACK};
use balance::push_right;

const WIDTH: f32 = 60.0;
const HEIGHT: i32 = 8;

/// A shove in degrees per second, every two seconds.
const SHOVES: [f32; 8] = [40.0, -55.0, 30.0, 60.0, -45.0, -60.0, 50.0, -30.0];

fn draw(cart: Cart, right: bool, shove: Option<f32>) -> String {
    let column = |metres: f32| ((metres / TRACK + 1.0) / 2.0 * WIDTH).round() as i32;
    let foot = column(cart.position);
    let mut picture = String::new();
    for row in (1..=HEIGHT).rev() {
        // Characters are about twice as high as they are wide.
        let tip = foot + (2.0 * row as f32 * cart.lean.to_radians().tan()).round() as i32;
        let pole = " ".repeat(tip.clamp(0, WIDTH as i32) as usize) + "o";
        picture += &format!("{pole}\x1b[K\n");
    }
    let wheels = if right { "[==>" } else { "<==]" };
    let before = " ".repeat((foot - 2).max(0) as usize);
    picture += &format!(
        "{before}{wheels}\x1b[K\n{}\n",
        "-".repeat(WIDTH as usize + 2)
    );
    let shove = shove.map_or_else(String::new, |shove| format!("shoved by {shove}°/s"));
    picture + &format!("pole leans {:>5.1}°  {shove}\x1b[K\n", cart.lean)
}

fn main() {
    let mut cart = Cart::default();
    let pause = 2 * RATE as usize;
    print!("\x1b[2J");
    for step in 0..SHOVES.len() * pause {
        let shove = SHOVES[step / pause];
        if step % pause == 0 {
            cart.falling += shove;
        }
        let right = push_right(cart);
        let recent = (step % pause < pause / 2).then_some(shove);
        print!("\x1b[H{}", draw(cart, right, recent));
        cart = cart.pushed(right);
        assert!(cart.is_up(), "the pole fell after {step} steps");
        sleep(Duration::from_secs_f32(1.0 / RATE));
    }
}
