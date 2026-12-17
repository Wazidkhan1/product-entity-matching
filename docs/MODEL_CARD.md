# Model card

## Task and intended use

Binary matching of product offers describing the same exact benchmark entity.
The embedding model also supports candidate retrieval. Intended for research,
portfolio demonstrations, and offline catalogue experiments.

## Model and training

Base: `sentence-transformers/paraphrase-MiniLM-L3-v2`, resolved commit
`4ca70771034acceecb2e72475f72050fcdde4ddc`. The original model's terms continue
to apply. Inputs are normalized title, brand, and up to 600 description characters,
tokenized to at most 128 tokens in the supplied experiment.

All encoder parameters are fine-tuned with a cosine triplet-margin loss, margin
0.2. The supplied experiment uses AdamW, learning rate 2e-5, weight decay 0.01,
linear decay after 10% warmup, gradient clipping at 1.0, batch size 16, three epochs,
and 1,000 oriented triplets. CPU threads are capped at four. The model is selected
by validation average precision; its decision threshold is selected on validation.

The pretrained, random-negative, and hard-negative runs are preserved separately.
Exact triplets, histories, checkpoint hashes, selected epoch, environment, and
measured durations are stored beside each checkpoint. The report records actual
outcomes; none of these methods is guaranteed to improve on a strong baseline.

## Evaluation

See `reports/verified/` and the corresponding local experiment directory for
measured results, frozen operating points, and data fingerprints. The default
test set has 500 product entities unseen during training and validation. The
first experiment is single-seed; it does not support statistical significance
or state-of-the-art claims.

## Limitations

The model can confuse nearly identical variants, accessories, product bundles,
and listings with incomplete specifications. Normalization preserves numbers,
but the encoder is not guaranteed to reason correctly about capacities or model
codes. Multilingual web listings and missing brands add distribution shift.

A similarity above the threshold is a model prediction, not a verified identity
or calibrated probability. Manual review or stricter operating points are needed
before merging real catalogue records. This project does not automatically merge
or delete any external product records.
