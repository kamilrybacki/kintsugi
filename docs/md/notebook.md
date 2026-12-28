# A notebook

You can try things out in Jupyter before you put them in a program. [digits.ipynb](https://github.com/kamilrybacki/nemalite/blob/main/examples/notebooks/digits.ipynb) teaches a network to read handwritten digits. GitHub shows it with all results, and this page has the main parts.

![Twenty handwritten digits, 8 by 8 pixels each](https://kamilrybacki.github.io/nemalite/images/digits-draw.svg)

The images come from [E. Alpaydin and C. Kaynak](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits).

## Set it up

Install [Jupyter](https://jupyter.org/install) and a kernel for Rust. The kernel takes some minutes to compile.

```sh
cargo install evcxr_jupyter && evcxr_jupyter --install
git clone https://github.com/kamilrybacki/nemalite
jupyter lab nemalite/examples/notebooks/digits.ipynb
```

The first cell loads Nemalite:

```rust
:dep nemalite = { git = "https://github.com/kamilrybacki/nemalite", features = ["online-tuning"] }
:dep compiler = { git = "https://github.com/kamilrybacki/nemalite", features = ["online-tuning"] }

use compiler::{adapters::*, domain::*, services::*};
use nemalite::domain::Activation;
use nemalite::{EvalCase, Feature, FeatureDecode, FeatureEncode, WeightArtifact, nematic_fn};
```

## Declare the function

An image is 64 numbers and the answer is one of ten digits. The eval suite has a typical example of each, and weights that misread any of them are refused.

```rust
/// Rows of digits.csv, one for each digit from 0 to 9.
pub const TYPICAL: [usize; 10] = [642, 1040, 310, 859, 1387, 1075, 360, 983, 148, 635];

pub fn typical_digits() -> Vec<EvalCase<Image, Digit>> {
    let all = load();
    TYPICAL.iter().map(|&row| EvalCase::new(all[row].0, all[row].1)).collect()
}

#[nematic_fn(
    behavior = "Reads a handwritten digit.",
    eval_suite = [typical_digits],
    hidden = 32
)]
pub fn read_digit(image: Image) -> Digit;
```

## Train it

The images are already labelled, so there's no teacher. This trains on 1,427 of them and tries the last 360:

```text
329 of 360 unseen digits read correctly
9688 bytes of weights, trained in 39 ms
```

With fewer labels, the eval suite does its job:

```text
   50 labels: refused, 2 of 10 eval cases fail
  100 labels: refused, 1 of 10 eval cases fail
  200 labels: refused, 1 of 10 eval cases fail
  400 labels: 87.2% right
  800 labels: 89.7% right
 1427 labels: 91.4% right
```

A simpler method does better here. If you look for the most similar of the known images, you get 95.6% right. But you have to keep all of them around, and the network fits into 10 KB.

## Look at the mistakes

This is where a notebook helps. First the right answer, then what the network read:

![The 31 digits the network misread. Eight of them are a 1 with a long hook](https://kamilrybacki.github.io/nemalite/images/digits-mistakes.svg)

Many are a 1 with a long hook, which looks like a 9 to the network. More examples of those would help.

## Let it say "not sure"

```rust
pub fn sure(outputs: &[f32; 10]) -> Option<Digit> {
    let digit = Digit::read(outputs);
    let clear = (outputs.iter().enumerate())
        .all(|(index, &value)| if index == digit.0 { value > 0.9 } else { value < 0.1 });
    clear.then_some(digit)
}

let answers: Vec<_> = (unseen.iter())
    .filter_map(|(image, digit)| Some((*digit, sure(&outputs(&weights, image))?)))
    .collect();
let wrong = answers.iter().filter(|(digit, read)| digit != read).count();
println!("sure about {} of {}, {wrong} of them wrong", answers.len(), unseen.len());
```

```text
sure about 263 of 360, 5 of them wrong
```

So 5 mistakes are left instead of 31, and 97 images go to a person.
