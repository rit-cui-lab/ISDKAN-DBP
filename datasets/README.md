# DBP-BENCH

DBP-Bench is a unified, non-redundant benchmark for evaluating DNA-binding protein predictors. It provides predefined training and independent-test splits in two evaluation tiers: **DBP-Bench-Natural** and **DBP-Bench-Matched**. The matched tier uses sequence-length matching to support evaluation with reduced differences in protein length between the positive and negative classes.


## Dataset organization

The datasets are located in `datasets/dbp_bench_natural/` and `datasets/dbp_bench_matched/`. Each tier contains four CSV files, separating positive and negative examples within the training and test splits:

- `*_train_positive.csv`: DNA-binding proteins in the training set.
- `*_train_negative.csv`: non-DNA-binding proteins in the training set.
- `*_test_positive.csv`: DNA-binding proteins in the independent test set.
- `*_test_negative.csv`: non-DNA-binding proteins in the independent test set.

Each tier also includes a `per_source_files/` directory containing the corresponding files organized by source dataset.

## Length-matching scripts

The script used to generate the length-matched tier is included in `datasets/`:

- `length_matching.py`: length matching for the training split.

The script can be run as follows from the `/datasets` directory:
```bash
python length_matching.py \
  --positive-input "/path/to/positive_input.csv" \
  --negative-input "/path/to/negative_input.csv" \
  --positive-output "/path/to/output/positive_matched.csv" \
  --negative-output "/path/to/output/negative_matched.csv"
```


## Directory structure

```text
datasets/
├── dbp_bench_natural/
    ├── per_source_files/
    ├── dbp_bench_natural_train_positive.csv
    ├── dbp_bench_natural_train_negative.csv
    ├── dbp_bench_natural_test_positive.csv
    └── dbp_bench_natural_test_negative.csv
├── dbp_bench_matched/
    ├── per_source_files/
    ├── dbp_bench_matched_train_positive.csv
    ├── dbp_bench_matched_train_negative.csv
    ├── dbp_bench_matched_test_positive.csv
    └── dbp_bench_matched_test_negative.csv
└── length_matching.py
```