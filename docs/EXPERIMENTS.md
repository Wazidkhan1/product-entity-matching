# Experiment design

## Question

Can domain fine-tuning improve exact product matching on entities absent from
training, and do mined hard negatives improve upon random negatives at the same
training budget?

## Controlled comparisons

| System | Fitted on training | What it tests |
| --- | --- | --- |
| Fuzzy | Nothing | Token-order-tolerant string similarity |
| Features | Logistic regression and scaling | Strong explicit similarity/variant features |
| TF-IDF | Character n-gram vocabulary and IDF | Lexical representation baseline |
| Pretrained | No domain updates | Off-the-shelf semantic representation |
| Fine-tuned random | All encoder parameters | Benefit of domain supervision |
| Fine-tuned hard | All encoder parameters | Effect of negative selection |

Fuzzy matching uses title text. The feature model uses title and description
similarities, brand availability/equality, numeric-token agreement, and relative
prices only when both prices are positive and currencies match. TF-IDF and
transformers share title/brand/description serialization. Consequently, the
feature-versus-embedding comparison is a practical-system comparison rather
than a strict architecture-only ablation. The two neural training runs form the
controlled negative-selection ablation.

The neural runs share initial weights, seed, serialization, token length,
positive pairs, triplet count, epochs, batch size, optimiser, schedule, loss, and
selection protocol. Mining is done once using the initial pretrained encoder.
Every positive pair is oriented both ways. A random run samples another entity;
a hard run chooses its highest-similarity eligible offer. No test or validation
offer enters mining. Ground-truth training entity IDs support negative selection
but are never model inputs.

## Leakage and selection

- Training, retained validation, and test entities must be mutually disjoint.
- The TF-IDF vocabulary and feature scaler are fitted only on training.
- Checkpoints maximise validation average precision, with validation F1 as a tie-breaker.
- Decision thresholds maximise validation F1 by default. Optional precision-target
  selection maximises validation recall subject to the requested precision.
- The saved checkpoint is reloaded before its operating point is frozen.
- All systems finish training/selection before any test scoring in `run`.
- Data/model checksums detect accidental edits between training and evaluation.

The unseen-validation release requires additional filtering in this project.
This changes the validation composition and prevalence, so the protocol is not
an exact reproduction of the published WDC baseline table. Test pairs are not
rebalanced. Validation precision targets are not promises of test precision.

## Reported measurements

Pairwise precision, recall, F1, average precision, ROC-AUC, confusion counts, and
false-positive rate on the benchmark's difficult negatives. Additional slices
show missing brands and differing numeric tokens. All predictions and error
examples remain available for auditing.

Embedding and TF-IDF runs additionally report leave-one-offer-out retrieval on
the held-out catalogue. The query itself is excluded. Recall@k is the fraction
of other offers from the true entity retrieved in the first k results, averaged
over queries having at least one relevant offer. MRR uses the first relevant
offer. These retrieval diagnostics are separate from official pair classification.

Throughput includes encoding a split but excludes model loading. It is a local
measurement, not a benchmark of warmed-up production requests. Repeated calls,
batch size, hardware, and catalogue size change latency.

## Repetitions and extensions

The included first run uses seed 42 and a compact encoder. For a stronger study,
run seeds 7, 21, and 42 with independent output directories and report means and
standard deviations. Choose hyperparameters on validation before examining final
test performance. If making changes after inspecting the test errors, report that
development honestly and use a new external holdout for a fresh quality claim.

Useful next experiments are training-set-size ablations, larger encoders,
attribute dropout, a pairwise cross-encoder, and a separate candidate-generation
benchmark. A single-seed result and a comparison to three conventional baselines
do not establish state-of-the-art performance.
