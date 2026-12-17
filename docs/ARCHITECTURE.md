# Architecture

```mermaid
flowchart TD
    A[Official archives] --> B[Canonical products and labelled pairs]
    B --> C[Split and integrity audit]
    C --> D[Training offers]
    C --> E[Validation offers]
    C --> F[Held-out test offers]
    D --> G[Fuzzy, features, TF-IDF]
    D --> H[Pretrained encoder]
    H --> I[Random and hard-negative mining]
    I --> J[Contrastive fine-tuning]
    E --> K[Checkpoint and threshold selection]
    G --> K
    H --> K
    J --> K
    K --> L[Frozen artifacts]
    L --> M[Test evaluation and error analysis]
    F --> M
    L --> N[Pair API and catalogue index]
```

`schema.py` owns normalization and serialization. `data.py` owns ingestion,
canonicalization, and split checks. `models.py` defines interchangeable pair
scorers. `mining.py` selects training triplets in memory-bounded batches.
`experiments.py` owns optimisation, selection, provenance, and orchestration.
`evaluation.py` writes frozen-threshold results and error examples.
`inference.py` provides pair matching and a reusable exact cosine catalogue index.
`api.py` exposes local inference without exposing filesystem/model selection to
request callers. `cli.py` makes each step independently runnable.

The training artifact is self-contained: a local checkpoint, checksums, tokenizer,
pooling configuration, frozen operating point, and metadata. Inference does not
need training labels or entity IDs as features. Model IDs in catalogue records
only identify returned offers.

Data preparation never extracts arbitrary archive paths. Existing run/data/index
directories are rejected rather than overwritten. JSONL and NumPy prediction/index
formats do not require object deserialization. Scikit-learn baseline artifacts use
joblib and should only be loaded from trusted local runs.
