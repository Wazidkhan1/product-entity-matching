# Measured results and limitations

The completed experiment uses the supplied small-data CPU configuration and seed
42. Checkpoints and operating points were fixed using validation data before
scoring the official unseen-product test pairs. There are 4,500 test pairs,
including 500 matches, involving 500 entities absent from training and retained
validation. These results are from actual local training and inference.

| System | Precision | Recall | F1 | Average precision |
| --- | ---: | ---: | ---: | ---: |
| Fuzzy titles | 0.1803 | 0.9500 | 0.3030 | 0.2269 |
| Supervised features | 0.2206 | 0.9160 | 0.3556 | **0.4314** |
| Character TF-IDF | 0.2120 | 0.9220 | 0.3447 | 0.2565 |
| Pretrained embeddings | 0.2085 | 0.9220 | 0.3401 | 0.2520 |
| Random-negative fine-tuning | 0.2000 | 0.9740 | 0.3319 | 0.2608 |
| Hard-negative fine-tuning | **0.3121** | 0.7540 | **0.4415** | 0.3843 |

## Findings

Hard-negative fine-tuning improves the pretrained encoder's F1 and ranking
quality under this protocol. Random-negative training reduces its loss but does
not improve F1. Initial negative cosine similarity averages 0.788 for hard mining
and 0.275 for random mining, confirming that the two runs face different examples.
Both runs use the same initial checkpoint, positives, seed, and training budget.

The feature model has the highest average precision. The fine-tuned hard-negative
model has the highest F1 at the frozen validation-selected thresholds. These
measurements describe different aspects of performance; neither supports a claim
that the neural model dominates every baseline or every operating point.

Within-catalogue retrieval Recall@1 increases from 0.383 for the pretrained encoder
to 0.483 after hard-negative training. Recall@10 falls from 0.916 to 0.859. The
model improves top-ranked retrieval while losing some broader candidate coverage.

## Known failure

The supplied `examples/pair.json` compares a Samsung Galaxy S23 128 GB listing
with a 256 GB listing. They should be separate variants. The trained model gives
cosine similarity 0.871856 against a threshold of 0.597240 and predicts a match.
This is a visible false positive, not a successful demonstration. Numeric
differences remain an important error category. The model's measured test
precision of 0.3121 also makes it unsuitable for automatic catalogue merging.

## Scope of the evidence

The filtered validation positive fraction is 250/897; the test fraction is
500/4,500. This distribution difference can affect threshold transfer. Scores are
not calibrated probabilities. The validation protocol differs from the published
benchmark's original validation setup because overlapping entities were removed.

This is a compact three-epoch, single-seed experiment. No repeated-seed confidence
intervals, production-scale performance, or state-of-the-art claims are made.
Future modelling changes should use validation for development and a fresh
external holdout for new quality claims after inspecting these test results.

See the [portable verified report](../reports/verified/REPORT.md), its data manifest,
and `verification.json`. Full prediction and error records remain in the local
`artifacts/wdc-small-seed42/` directory.
