# Product matching experiment

Dataset fingerprint: `b1faa4b8b717248e8073c63eb3d6a225582a0f3d402a19a3d1ab2d37dd227c19`

All operating thresholds were frozen using validation data before test evaluation.
Test products are entity-disjoint from training and validation.

| Model | Precision | Recall | F1 | Average precision |
| --- | ---: | ---: | ---: | ---: |
| fuzzy | 0.1803 | 0.9500 | 0.3030 | 0.2269 |
| features | 0.2206 | 0.9160 | 0.3556 | 0.4314 |
| tfidf | 0.2120 | 0.9220 | 0.3447 | 0.2565 |
| pretrained | 0.2085 | 0.9220 | 0.3401 | 0.2520 |
| finetuned_random | 0.2000 | 0.9740 | 0.3319 | 0.2608 |
| finetuned_hard | 0.3121 | 0.7540 | 0.4415 | 0.3843 |

Average precision is a ranking metric; F1 uses the frozen validation threshold.
Similarity and classifier scores are not calibrated match probabilities.
Inspect each run's errors.jsonl and test_metrics.json for failure slices.
Within-catalogue retrieval is a separate diagnostic from WDC pair classification.
Timing is local CPU/GPU throughput, not an inference-service SLA.
