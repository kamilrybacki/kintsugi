# Start with a worm

The first brains belonged to small worms, and what they did was steer. It still works: *C. elegans* finds its food with 302 neurons, and a robot vacuum finds the dust with even less. Neither has a map. Both take the same small decision over and over: go on, or turn around?

That makes a worm a good way to see what a nematic function is. These are fourteen of them. Drag the salt, tap the plate to put something in their way, or change what salt has meant to them.

[It moves on the website](https://kamilrybacki.github.io/nemalite/#worm)

They come from [examples/worm](https://github.com/kamilrybacki/nemalite/tree/main/examples/worm), which also draws one in your terminal:

```sh
cargo run --release -p worm
```

## It steers

A worm doesn't know where it is. These three values are all it has:

```rust
/// All that the worm knows at the moment of a decision.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Sensed {
    /// Salt at the nose, in millimoles per litre.
    pub salt: f32,
    /// How much more or less that is than five seconds ago.
    pub change: f32,
    /// Something is in the way.
    pub touched: bool,
}

impl FeatureEncode for Sensed {
    const FEATURES: &'static [Feature] = &[
        Feature::range("salt", 0.0, 100.0),
        Feature::range("change", -5.0, 5.0),
        Feature::flag("touched"),
    ];

    fn write(&self, out: &mut [f32]) {
        out.copy_from_slice(&[self.salt, self.change, f32::from(self.touched)]);
    }
}
```

For a robot vacuum it would be dust, more or less of it than before, and the bumper. One answer comes out:

```rust
#[nematic_fn(
    behavior = "Decides whether a worm turns around. It has found food where the salt was, so it \
                goes on while things get saltier.",
    eval_suite = [toward_salt],
    always = [a_touch_turns_it_around]
)]
pub fn turn_when_fed(sensed: Sensed) -> bool;
```

Every five seconds the worm asks whether to turn around. It can't choose where it ends up when it does: it backs up, curls and leaves in any direction. If it does that more often when things get worse, it still arrives.

## It learns

What salt means depends on the life a worm has had. Where it has found food near salt, it looks for salt. Where it has starved in salt, [it stays away from it](https://pmc.ncbi.nlm.nih.gov/articles/PMC6744849). The nerves are the same, only the experience is different.

Here, experience is a list of labels. Forty worms crawl about without knowing anything. After each step they look back: half a minute later, was there more to eat or less?

```rust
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
```

That gives 835 labels. One worm learns that food is where the salt is, and the other that it's where the salt isn't. Everything else is the same.

![Two worms on the same plate for an hour. The one that has found food in salt before crawls to the salt and stays there. The one that has starved in salt leaves it and crawls everywhere else.](https://kamilrybacki.github.io/nemalite/images/worm.svg)

This is what happens to 2,000 worms in an hour, on plates that they have never seen:

| | Mean salt | Time where the salt is |
|---|---|---|
| Never taught, turns around at random | 20 mmol/l | 15% |
| **Has found food in salt** | 92 mmol/l | 95% |
| **Has starved in salt** | 1.5 mmol/l | 0.4% |
| An `if`: turn around when there's less salt | 94 mmol/l | 96% |

The `if` in the last line is just as good. If you can write it, write it. The point is that nobody wrote the other two: they come from looking back. Most decisions worth a network are of the kind where you know afterwards whether it was right, but can't say the rule.

## It has reflexes

Some things aren't up for discussion. When something touches a worm's nose, it turns around, and no experience with salt changes that. In the forty lives above, a touch is rare. A network could well learn to ignore it.

So it isn't learned. It's a law:

```rust
/// Whatever it has learned about salt.
fn a_touch_turns_it_around() -> Law<bool> {
    Law::when(is("touched")).returns(true)
}
```

Both worms have it. It is proven for every amount of salt and every change of it, and without the proof there are no weights. [How laws work](laws.md)

## It keeps what it has learned

This is where the worm stops being a good example. It forgets, and what it has learned goes with it.

A nematic keeps it. That's a liquid whose long molecules line up like threads. As long as you pull at them, they turn. But there are displays in which they [stay as they are when the power goes off](https://patents.google.com/patent/HK1069640B/en), so the picture stays as well.

A nematic function has the same two states:

| | Liquid | Solid |
|---|---|---|
| In code | `turn_when_fed::unfreeze()` | `turn_when_fed(sensed)` |
| Labels | move it | can't reach it |
| Training code | in the build | not in the build |
| Where it is | in memory | in `.nemalite/`, 372 bytes |

`freeze` turns one into the other, if every law is proven and every eval case passes. The same labels always give the same bytes. So you can look at what a function has learned, go back to what it knew last week, and be sure that nothing changes while nobody is looking.

## The parts again

| A worm, a robot vacuum | A nematic function |
|---|---|
| Salt at the nose, dust under the brush | [the input](quickstart.md#describe-the-input) |
| Go on or turn around | [what it returns](examples.md) |
| What came of it | [labels](teachers.md), also [while the program runs](shadow-mode.md) |
| Nose touched, bumper pressed | [a law](laws.md) |
| — | [freezing](how-it-works.md#freezing) |

The [quickstart](quickstart.md) does the same with support tickets.

> The numbers of the worm are real: about 1 mm long, 0.2 mm per second, on a plate of 9 cm. The rest is a simulation in 150 lines. The idea to begin with steering comes from *A Brief History of Intelligence* by Max Bennett.
