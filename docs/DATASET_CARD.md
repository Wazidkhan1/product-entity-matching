# Dataset card

Source: [WDC Products](https://webdatacommons.org/largescaleproductcorpus/wdc-products/),
by Ralph Peeters, Reng Chiz Der, and Christian Bizer. Use the original provider's
terms and citation when distributing research results.

This project downloads pairwise benchmark archives, not the multi-gigabyte raw
web corpus. Titles, descriptions, brands, prices, and currencies are imported.
Offer IDs and entity IDs support auditing; labels and hardness flags support
training/evaluation. Identity fields never appear in serialized model text.

## Prepared protocol

The default selects 80% corner-case construction, small training size, and the
official 100%-unseen-product test set. It imports the additional validation
release and removes validation entities overlapping training or test. Split
membership is determined before fitting or scoring models.

Observed after preparation:

| Split | Offers | Entities | Pairs | Positive pairs |
| --- | ---: | ---: | ---: | ---: |
| Training | 1,000 | 500 | 2,500 | 500 |
| Validation after filtering | 500 | 250 | 897 | 250 |
| Test | 1,000 | 500 | 4,500 | 500 |

The additional validation file initially contained 1,000 offers and 2,500 pairs.
Filtering removed 500 offers from 250 overlapping entities. The manifest records
this operation, raw archive SHA-256 digests, per-split counts, missing brands,
duplicate removal counts, cross-split overlaps, and the prepared-data fingerprint.
All three observed split comparisons have zero shared offer IDs, entity IDs, and
identical serialized model inputs.

## Limitations

The benchmark is web-derived, multilingual, incomplete, and potentially noisy.
The same entity can have inconsistent descriptions or missing brand metadata.
Entity IDs are treated as the benchmark's ground truth, not perfect knowledge.
Similar text alone cannot reliably distinguish every product variant.

Prices from different currencies are never directly compared. No currency
conversion or current pricing is inferred. The data are a historical research
benchmark; results do not imply performance on a present-day merchant catalogue.

The synthetic fixture has explicitly fictional brands and deterministic templates.
It exists to verify pipeline behaviour and must not be reported as real accuracy.
