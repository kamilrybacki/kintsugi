# Reading receipts

[examples/receipts](https://github.com/kamilrybacki/nemalite/tree/main/examples/receipts) turns the text of a scanned receipt into a record: shop, address, date and total. Four nematic functions take the decisions that are hard to write down. Together they take up 2528 bytes.

```sh
git clone https://github.com/kamilrybacki/nemalite && cd nemalite
cargo run --release -p receipts -- examples/receipts/samples/*.csv
```

```text
examples/receipts/samples/kiln.csv
  shop     GOLDEN KILN CERAMICS SDN BHD
  address  NO. 12, JALAN TEMBIKAR 3, TAMAN CONTOH, 40000 SHAH ALAM, SELANGOR
  date     2026-03-14
  total    150.00
  ok
```

This receipt is made up. The networks learned from real ones.

## Who decides what

| Step | Decided by | Bytes |
|---|---|---|
| Find rows, dates and amounts | ordinary code | |
| Is this the name of the shop? | `names_the_shop` | 660 |
| Does this belong to its address? | `part_of_address` | 356 |
| Was this amount paid in the end? | `looks_like_total` | 1332 |
| Should a person check the result? | `needs_a_look` | 180 |

## One of the four

A receipt is full of amounts: prices, a subtotal, tax, cash, change. Rows say "total" in too many ways to list them, so a network decides:

```rust
#[nematic_fn(
    behavior = "Whether an amount on a receipt is what the customer \
                had to pay in the end, after tax, discount and \
                rounding. Not the subtotal, the cash handed over or \
                the change.",
    eval_suite = [totals]
)]
pub fn looks_like_total(amount: Amount) -> Score;
```

It sees 18 numbers and flags about an amount, such as its position on the page and whether the row mentions tax. The program scores every amount and takes the best one:

```rust
let scored: Vec<_> = (amounts(page).into_iter())
    .map(|(cents, amount)| (cents, amount, looks_like_total(amount).0))
    .collect();
let best = (scored.iter()).max_by(|a, b| a.2.total_cmp(&b.2));
```

## A function that watches the others

`needs_a_look` sees how sure the other functions were, and whether the simplest rule comes to the same total. A missing date or total needs no network to notice:

```rust
pub fn read(page: &Page) -> Record {
    let (record, reading) = read_unchecked(page);
    // What can be written down stays code, whatever the network thinks.
    let incomplete = record.date.is_none() || record.total.is_none();
    Record {
        check: incomplete || needs_a_look(reading).0 > DOUBT,
        ..record
    }
}
```

It has to learn from mistakes on shops that are new to the other functions. So those were trained five times, each time without a fifth of the shops, and read the receipts that were left out.

## How well it reads

People wrote down the answers for the 626 receipts of the [SROIE](https://arxiv.org/abs/2103.10213) dataset. 488 were used for learning. The other 138 come from 46 shops that the networks have never seen:

| | Simple rule | Program | Every shop counted once |
|---|---|---|---|
| Total | 92 (last row that says "total") | 134 | 96% |
| Name of the shop | 113 (first row) | 126 | 79% |
| Date | | 138 (ordinary code) | 100% |
| All three | | 123 | |

One shop has 42 of those receipts, which is why the last column is there.

`needs_a_look` sends 22 of the 138 to a person. Of the 116 it lets through, 108 are right, so eight mistakes get past it. That's too many for bookkeeping without anybody looking.

## What we learned

- **Look at the labels first.** "KILN SDN BHD (139386 X)" was marked as not being a name, because the answers leave out the registration number. Fixing that helped the name of the shop more than anything else.
- **What you can write down stays code.** Dates have known formats, and all 138 were right without a network.
- **Smaller was better.** With eight hidden units instead of two, `needs_a_look` let 26 mistakes through instead of 17 on the receipts used to choose its size.

## Train it yourself

```sh
examples/receipts/teach.sh
```

It downloads the receipts, labels, trains, proves and measures in about three minutes. The receipts aren't in the repository, because real people's names are on them. The recorded labels only contain what the networks see.
