# Receipts

A program that turns the text of a scanned receipt into a record: shop, address, date and total. Four neural
functions take the decisions that are hard to write down. Together their weights take up 2624 bytes.

```sh
cargo run --release -p receipts -- examples/receipts/samples/*.csv
```

```text
examples/receipts/samples/kiln.csv
  shop     GOLDEN KILN CERAMICS SDN BHD
  address  NO. 12, JALAN TEMBIKAR 3, TAMAN CONTOH, 40000 SHAH ALAM, SELANGOR
  date     2026-03-14
  total    150.00
  ok
examples/receipts/samples/torn.csv
  shop     LACQUER 50ML
  address  NO. 12, JALAN TEMBIKAR 3, TAMAN CONTOH, TEA BOWL
  date     ?
  total    49.00
  please check
```

Both samples are made up. The input is what text recognition returns: pieces of text and their corners.

## Who decides what

| Step | Decided by | Bytes | Proven for every input |
|---|---|---|---|
| Put pieces into rows, find dates and amounts | ordinary code | | |
| Which piece names the shop? | `names_the_shop` | 660 | a piece with a date never does |
| Which pieces are its address? | `part_of_address` | 356 | a piece with a date never is |
| Which amount was paid in the end? | `looks_like_total` | 1332 | |
| Should a person check the result? | `needs_a_look` | 276 | yes, if the date or total is missing |

The functions are declared in [`decisions.rs`](src/decisions.rs) and called in [`reader.rs`](src/reader.rs), like
any other function. The last one builds on the others: it sees how sure they were and learned from their mistakes.

## How well it reads

The answers come from people who read 626 receipts for the
[SROIE](https://rrc.cvc.uab.es/?ch=13) competition. All receipts of a shop are used either for training or
for measuring, so these 138 come from 46 shops that the networks have never seen:

| | Simple rule | This program |
|---|---|---|
| Total | 92 (the last row that says "total") | **128** |
| Shop | 106 (the first row) | 105 |
| Address | | 103 |
| Date | | 138 (ordinary code) |

Of the 114 receipts it calls ok, shop, date and total are right on 90. Of the 24 it wants checked, on 7.

What that says:

- **The total is where a network pays off.** Rows say "total" in too many ways to list them.
- **The shop's name is a draw here.** On the 209 receipts used to choose the size of the networks, the network got
  174 right and the rule 154.
- **Dates need no network.** Their formats can be written down.
- **Smaller was better.** With 12 hidden units instead of 4, `part_of_address` got 115 of those 209 addresses right
  instead of 167. It had learned the shops by heart.
- **It isn't ready for bookkeeping.** `needs_a_look` misses more than half of the wrong readings.

The rules are what you'd write in five minutes. With more time you'd write better ones.

## Train it again

```sh
examples/receipts/teach.sh
```

This downloads the data, labels, trains, proves and measures. The result is the same, byte for byte.

The receipts themselves aren't in this repository, because real people's names are on them. `.seams/labels/` only
contains the numbers and flags that the networks see. They are derived from SROIE by Huang et al.
([paper](https://arxiv.org/abs/2103.10213)), licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), in the version
[corrected by Zhang et al.](https://github.com/zzzDavid/ICDAR-2019-SROIE)
