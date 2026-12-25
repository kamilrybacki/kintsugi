# Notebooks

[`digits.ipynb`](digits.ipynb) teaches a network of 10 KB to read handwritten digits, in Rust. GitHub shows it with all
results. To run it yourself you need [Jupyter](https://jupyter.org/install) and a kernel for Rust, which takes some
minutes to compile:

```sh
cargo install evcxr_jupyter && evcxr_jupyter --install
jupyter lab digits.ipynb
```

The images are the test set of [Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits)
by E. Alpaydin and C. Kaynak, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
