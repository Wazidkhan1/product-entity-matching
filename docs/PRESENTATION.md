# Explaining the project

## The problem in one sentence

Recognise the same exact product across inconsistent seller listings while keeping
similar but different variants separate.

An **offer** is one seller's listing. An **entity** is the underlying product.
Different offers can refer to one entity. Entity matching predicts equivalence,
not merely whether two descriptions discuss similar items.

## Why this needs more than string similarity

A matching pair may have abbreviations, reordered words, missing brands, different
languages, or a short title on one side and a verbose description on the other.
A non-matching pair may differ only by storage capacity, model generation, lens
mount, pack size, or a product-versus-accessory distinction.

Semantic embeddings can bring near-identical variants too close together. The
project tests whether domain-specific supervision helps separate them.

## What is trained

The conventional feature baseline trains logistic regression. The neural runs
fine-tune a pretrained transformer encoder's parameters; this is actual gradient
training, not simply calls to a hosted embedding API.

For an anchor listing `a`, a matching listing `p`, and a different product `n`,
the neural loss is:

```text
max(0, margin + cosine(a, n) - cosine(a, p))
```

It penalises a negative that is too close relative to the positive. Random
negatives can already be far away and provide little gradient. Hard-negative
mining deliberately finds other product entities that the initial encoder places
near the anchor. Label noise can make aggressive hard mining harmful, so its
benefit is measured rather than assumed.

## The experiment that matters

Compare the unchanged pretrained encoder with random-negative and hard-negative
fine-tuning. Keep the encoder, positives, data splits, training budget, optimiser,
and selection procedure fixed. The main variable is how negatives are selected.

Then evaluate on product entities absent from training and validation. A random
pair split could put different listings of the same entity into both training
and test, making generalisation appear stronger than it is.

## Reading the results

- **Precision:** among predicted matches, how many are true matches?
- **Recall:** among true matches, how many are found?
- **F1:** their harmonic mean at the saved validation-selected operating point.
- **Average precision:** ranking quality over decision thresholds.
- **Hard-negative false-positive rate:** how often difficult non-matches are merged.
- **Recall@k and MRR:** whether matching listings appear near the top of catalogue search.

Good retrieval can coexist with weak exact-match classification. A model may
retrieve the right product family but still confuse its variants. Examine both
the matching metrics and saved error examples.

## What to demonstrate

1. Show the dataset manifest and zero cross-split entity overlaps.
2. Show an actual mined triplet and explain why the negative is difficult.
3. Show loss/validation histories and the selected checkpoint.
4. Compare all systems using the held-out results and PR plot.
5. Open a false positive and a false negative and explain the limitation.
6. Run a pair prediction and catalogue search using the saved local model.

Only quote metrics present in the verified report. The first experiment is a
compact, single-seed study. Repeated seeds, external catalogue validation, and
production scaling remain further work, not completed achievements.
