# Product Entity Matching

Learn whether two seller listings describe the **same exact product**, including its
variant. A 128 GB phone and its 256 GB sibling should remain separate even when
their descriptions are almost identical.

This project provides a complete Python experiment: real benchmark ingestion,
leakage audits, three conventional baselines, pretrained embeddings, contrastive
fine-tuning, random-versus-hard-negative comparison, frozen-threshold evaluation,
catalogue retrieval, and a local prediction API. No paid API or UI is required.

## Start on this computer

The isolated Python runtime and dependencies are already installed in `.tools/`.
From this directory in PowerShell:

```powershell
.\Run Project.cmd --help
.\Run Project.cmd audit --data data/prepared/wdc-small
.\Run Project.cmd predict --run artifacts/wdc-small-seed42/finetuned_hard --input examples/matching_pair.json
```

Read the measured experiment report in
`artifacts/wdc-small-seed42/REPORT.md`. A portable copy of verified results is kept
under [reports/verified/](reports/verified/REPORT.md) after a completed run.
Read [the measured findings and limitations](docs/RESULTS.md) before interpreting
predictions. The example inputs are illustrations rather than benchmark results.
`examples/pair.json` is a deliberately difficult 128 GB versus 256 GB non-match;
the current compact model incorrectly predicts a match for it. That failure is
retained and documented.

## Install on another computer

Use Python **3.12** for the tested environment. Python 3.11 is also supported.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -e ".[neural,api,dev]"
```

`requirements-tested-windows.txt` records the complete environment used for the
verified Windows CPU run. It is an environment snapshot, including the CPU-specific
PyTorch wheel, rather than a universal cross-platform lockfile.

On Linux/macOS replace `.\.venv\Scripts\python.exe` with `.venv/bin/python` and
use `python -m product_match` with that interpreter. Install `.[api,dev]` if only
running conventional baselines. A CUDA-enabled PyTorch installation can be used
with `"device": "cuda"` in an experiment config. Downloads require internet;
prepared datasets, local checkpoints, inference, and tests then work offline.

## Reproduce the real experiment

All commands below run **from this project's directory**. Outputs must be new or
empty directories; existing data and experiment runs are never silently replaced.

```powershell
.\Run Project.cmd prepare-wdc --size small --hardness 80
.\Run Project.cmd download-model --output artifacts/base-model
.\Run Project.cmd run --config configs/wdc-small.json
```

On this computer these outputs already exist. To repeat an experiment, copy the
JSON config and change `output` (and `seed`, if appropriate). Do not delete a
completed run to reuse its name. The compact three-layer MiniLM encoder is chosen
to make CPU experiments practical; it is not claimed to be the strongest encoder.

The workflow:

1. Import official training and unseen-product test pairs from WDC Products.
2. Filter the additional validation release to remove all training/test entities.
3. Verify offer references, labels, duplicates, IDs, entity separation, and hashes.
4. Fit fuzzy, feature-logistic-regression, and character TF-IDF baselines.
5. Evaluate and preserve the pretrained embedding checkpoint.
6. Mine random and hard negatives using **training products only**.
7. Fine-tune two identical initial encoders using the same training budget.
8. Select checkpoints by validation average precision and thresholds by validation F1.
9. Evaluate all frozen systems on the test split and write comparisons and errors.

The hard-negative run uses a cosine triplet-margin loss. Every mined negative is
from a different known product entity. Other aliases of the positive product are
excluded. There are no implicit in-batch negatives that might introduce false
negative pairs. The epoch with the best validation average precision is retained.

See [experiment design](docs/EXPERIMENTS.md), the [dataset card](docs/DATASET_CARD.md),
and the [architecture](docs/ARCHITECTURE.md) for the protocol and limitations.

## Outputs and interpretation

Each experiment writes:

| Artifact | Purpose |
| --- | --- |
| `REPORT.md`, `comparison.csv`, `comparison.json` | Measured model comparisons |
| `precision_recall.svg`, `precision_recall.png` | Standalone precision–recall plots |
| `<model>/metadata.json` | Dataset/model fingerprints, environment, training details |
| `<model>/operating_point.json` | Frozen validation-selected decision threshold |
| `<model>/test_predictions.jsonl` | All labelled pair predictions |
| `<model>/errors.jsonl` | False matches and missed matches, ordered by margin |
| `<model>/test_metrics.json` | Metrics, error slices, retrieval diagnostics, timing |
| `finetuned_*/history.json` | Epoch loss and validation metrics |
| `finetuned_*/training_triplets.jsonl` | Exact training examples and mined negatives |

F1 measures decisions at a frozen threshold. Average precision measures ranking
over thresholds. Neither an embedding cosine score nor the feature model's output
is presented as a calibrated match probability. Fine-tuning and hard negatives
are hypotheses to test, not guaranteed improvements.

## Catalogue search and API

Create an index from a canonical products JSONL file. The benchmark test catalogue
can be used for a demo; indexing it for inference does not train the model.

```powershell
.\Run Project.cmd index --run artifacts/wdc-small-seed42/finetuned_hard --products data/prepared/wdc-small/test/products.jsonl --output artifacts/catalogue-index
.\Run Project.cmd search --run artifacts/wdc-small-seed42/finetuned_hard --index artifacts/catalogue-index --input examples/query.json --k 5
.\Run Project.cmd serve --run artifacts/wdc-small-seed42/finetuned_hard --index artifacts/catalogue-index
```

Open `http://127.0.0.1:8000/docs` for the API's interactive documentation.
`POST /match` accepts `{"left": {...}, "right": {...}}`.
`POST /search` accepts `{"product": {...}, "k": 5}`.
Both accept title, brand, description, price, and currency; only title is required.
Use `exclude_offer_id` during search when the query itself is in the catalogue.

The index uses exact cosine search with memory-mapped vectors. It is appropriate
for this benchmark scale, not a claim of million-product serving performance.
Only load trusted locally generated `joblib` baseline artifacts. The API is a
local demonstration service; authentication and multi-user hosting are outside scope.

## Fast offline demo and checks

```powershell
.\Run Project.cmd prepare-demo
.\Run Project.cmd run --config configs/demo.json
.\.tools\python\python.exe -m pytest -q
.\.tools\python\python.exe -m ruff check src tests scripts
```

The synthetic demo tests the wiring only. Its scores do not establish product
matching quality. Unit tests do not download models or datasets. The verified
benchmark run additionally exercises actual transformer forward/backward passes,
checkpoint saving/loading, mining, and final inference.

After a full run, independently check its predictions, recompute metrics, verify
checkpoint hashes, and confirm that fine-tuning actually changed parameter tensors:

```powershell
.\.tools\python\python.exe scripts/verify_run.py --run artifacts/wdc-small-seed42 --data data/prepared/wdc-small
.\.tools\python\python.exe scripts/smoke_api.py --run artifacts/wdc-small-seed42/finetuned_hard --index artifacts/catalogue-index
.\.tools\python\python.exe scripts/export_results.py --run artifacts/wdc-small-seed42 --data data/prepared/wdc-small --output reports/my-run
```

The export contains reports, metrics, histories, and provenance; checkpoints and
benchmark product records remain local. The included GitHub Actions workflow is
ready to use when this folder is the root of its own repository.

## References

- [WDC Products benchmark and downloads](https://webdatacommons.org/largescaleproductcorpus/wdc-products/)
- [Sentence Transformers](https://sbert.net/)
- [Compact pretrained model and its model card](https://huggingface.co/sentence-transformers/paraphrase-MiniLM-L3-v2)

Data and pretrained weights retain their original providers' terms. They are
downloaded separately and are not committed as part of the project's source.
