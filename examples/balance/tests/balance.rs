use balance::cart::Cart;
use balance::{planner, push_right};

#[test]
fn the_pole_stays_up_for_a_minute() {
    let mut cart = Cart {
        lean: 5.0,
        ..Cart::default()
    };
    for step in 0..3000 {
        cart = cart.pushed(push_right(cart));
        assert!(cart.is_up(), "fell after {step} steps: {cart:?}");
    }
}

#[test]
fn a_pole_without_pushes_in_its_favour_falls() {
    let mut cart = Cart::default();
    let steps = (0..500).take_while(|_| {
        cart = cart.pushed(true);
        cart.is_up()
    });
    assert!(steps.count() < 50);
    assert!(!planner::can_save(cart));
}
