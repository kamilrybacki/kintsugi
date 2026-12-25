# Receipts

A program that turns the text of a scanned receipt into a record: shop, address, date and total. Four neural
functions take the decisions that are hard to write down. Together their weights take up 2528 bytes.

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
| Should a person check the result? | `needs_a_look` | 180 | |
| Is the date or total missing? Then a person checks | ordinary code | | |

The functions are declared in [`decisions.rs`](src/decisions.rs) and called in [`reader.rs`](src/reader.rs), like
any other function. The last one builds on the others: it sees how sure they were and learned from their mistakes.

## How well it reads

The answers come from people who read 626 receipts for the
[SROIE](https://rrc.cvc.uab.es/?ch=13) competition. All receipts of a shop are used either for training or
for measuring, so these 138 come from 46 shops that the networks have never seen:

| | Simple rule | This program | Every shop counted once |
|---|---|---|---|
| Total | 92 (the last row that says "total") | **134** | 96% |
| Shop | 113 (the first row) | **126** | 79% |
| Date | | 138 (ordinary code) | 100% |
| Address | | 103 | |
| Shop, date and total | | 123 | |

One shop has 42 of the 138 receipts, and they all look alike. That's what the last column corrects for.

### Does it notice its mistakes?

| Receipts | Wrong | Shown to a person | Mistakes among those | Right among the rest |
|---|---|---|---|---|
| 488, by networks that hadn't seen the shop | 107 | 38% | 90 | 94% |
| 138 from the 46 test shops | 15 | 16% | 7 | 93% |

The first row was also used to choose the threshold and the size of the network, the second wasn't. What gets
through is about as reliable in both. That's still not enough for bookkeeping without anybody looking.

### What we learned

- **Look at the labels first.** The first version marked "KILN SDN BHD (139386 X)" as not being a name, because
  the answers leave out the registration number. Fixing that did more for the shop's name than anything else.
- **What you can write down stays code.** Dates have known formats. A missing total always needs a person, which is
  one `||` in [`reader.rs`](src/reader.rs). As a law, it made the network harder to train.
- **Smaller was better.** `needs_a_look` has two hidden units. With eight, it let 26 mistakes through instead of 17.
- **A second opinion helps.** One of its inputs is whether the simple rule agrees with the network.

The rules are what you'd write in five minutes. With more time you'd write better ones.

## Train it again

```sh
examples/receipts/teach.sh
```

This downloads the data, labels, trains, proves and measures, which takes about three minutes. The result is the
same, byte for byte. `needs_a_look` has to learn from mistakes on new shops, so the other three are trained five times
without a fifth of the shops first.

The receipts themselves aren't in this repository, because real people's names are on them. `.seams/labels/` only
contains the numbers and flags that the networks see. They are derived from SROIE by Huang et al.
([paper](https://arxiv.org/abs/2103.10213)), licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), in the version
[corrected by Zhang et al.](https://github.com/zzzDavid/ICDAR-2019-SROIE)
