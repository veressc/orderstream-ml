![OrderStream pipeline](docs/pipeline.svg)

# OrderStream

Which orders should a dispatcher check before promising a delivery? OrderStream simulates checkouts, cleans events in SQL and trains a delivery-risk classifier in bounded batches. The decision agent can recommend a review or abstain. It never sends a message.

[![CI](https://github.com/veressc/orderstream-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/veressc/orderstream-ml/actions/workflows/ci.yml)
**Python 3.12–3.14** · CPU · Synthetic data · [Разбор проекта на русском](docs/LEARN_RU.md) · [Первый урок Python и Git](https://github.com/veressc/modelgate-security/blob/main/practice/START_RU.md)

## Results

A replay of **1,000,000 synthetic orders** produced 1,020,000 events. After removing 20,000 replays and 19,067 invalid orders, 980,933 remained. The final time window contained 122,617 valid orders.

| Test policy | Precision | Recall | F1 | Cost per 1,000 orders ↓ |
| --- | ---: | ---: | ---: | ---: |
| Flag every 24-hour promise | 72.71% | 61.65% | 0.667 | 416.53 |
| Logistic model at 0.20 | 58.65% | **85.85%** | **0.697** | **276.43** |

A missed delay costs four units and a false alarm costs one. Under that assumption, the model lowered simulated cost by **33.6%** while increasing the proportion of unnecessary reviews. Check the dispatch team's capacity before using a lower threshold.

[Reference run](docs/reference.json) · [Tests](tests) · [Source](orderstream)

## Run it locally

From the repository root in Windows PowerShell, with Python 3.12–3.14 installed

~~~powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m orderstream demo --rows 1000000
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
~~~

<details>
<summary>Linux and macOS</summary>

~~~bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m orderstream demo --rows 1000000
.venv/bin/python -m unittest discover -s tests -v
~~~

</details>

### Inspect a decision

~~~powershell
.\.venv\Scripts\python.exe -m orderstream inspect 941893
~~~

With the million-order run and seed 42, this order travels 599 km with a 24-hour promise. The agent drafts an unsent review for a dispatcher. Try `884827` for monitoring and `1` for abstention. A plain `demo` runs 100,000 orders and prints IDs for that snapshot.

The current report lives in `artifacts/metrics.json`. Every run retains its own Parquet snapshot under `artifacts/`.

## Design decisions

1. [Generate events](orderstream/sql/generate.sql) by day and partition. Each retry shares its order's partition.
2. [Clean with DuckDB](orderstream/sql/clean.sql) using a window function, range checks and a label derived from the observed delivery. The six serving features only describe checkout time.
3. [Read batches](orderstream/data.py) of up to 25,000 original orders. A four-day gap between adjacent time windows lets delayed labels arrive. Train, validation and test cover 22, 5 and 5 days.
4. [Train incrementally](orderstream/model.py). Fit the scaler on training rows, freeze it, then use `partial_fit` with logistic loss. Select a threshold on validation by minimizing `FP + 4 × FN`.
5. [Replay the policy](orderstream/agent.py) with a fixed set of tools. Invalid or unavailable orders lead to abstention.

## Where the demo ends

This single-machine exercise demonstrates larger-than-batch processing. The 128 MB DuckDB setting applies to the database engine, not total Python memory. A real feed would also need cross-partition replay handling, drift checks and measured costs. The agent follows an explicit policy and uses a trained risk model. It has no LLM or external permissions.

## Explore the collection

[01 · OrderStream](https://github.com/veressc/orderstream-ml) · [02 · ModelGate](https://github.com/veressc/modelgate-security) · [03 · TinyLM Ops](https://github.com/veressc/tinylm-ops)
