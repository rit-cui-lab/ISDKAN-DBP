# ISDKAN-DBP

ISDKAN-DBP trains a protein classification model using ProtT5 and ProTrek embeddings. The training script performs embedding extraction, cross-validation, model training, evaluation, and artifact generation.

## Setup

Run the following commands from the project root:

```bash
conda create -n isdkan-dbp python=3.10.16
conda activate isdkan-dbp
pip install -r requirements.txt
```

Clone the required ProTrek repository into the project root. This creates the `ProTrek/` directory expected by `config.py`:

```bash
git clone https://github.com/westlake-repl/ProTrek.git
```

The resulting layout should include:

```text
ISDKAN-DBP/
├── ProTrek/
├── config.py
├── datasets/
├── main.py
└── requirements.txt
```

## Datasets

The `datasets/` directory contains both DBP-Bench dataset tiers: `dbp_bench_matched/` and `dbp_bench_natural/`. Each tier includes train/test positive and negative CSV files, along with `per_source_files/` containing the source datasets used for evaluation.

## Configuration

Review `config.py` before training and update any settings that differ from your environment:

- `POSITIVE_CSV`, `NEGATIVE_CSV`, `TEST_POSITIVE_CSV`, and `TEST_NEGATIVE_CSV` should point to the desired dataset files.
- `PROTT5_MODEL` and `ESM2_MODEL` specify the Hugging Face models used for embedding extraction.
- `PROTREK_CONFIG` must reference the model files inside the cloned `ProTrek/` directory.
- `DEVICE` automatically selects CUDA when it is available and otherwise uses the CPU.
- Training parameters such as `BATCH_SIZE`, `TEACHER_EPOCHS`, and `SELF_DISTILL_EPOCHS` can be adjusted as needed.

The default configuration uses the datasets included in this repository and the ProTrek checkpoint paths provided by the cloned repository.

## Training

Start model training from the project root:

```bash
python main.py
```

On the first run, the embedding models and ProTrek checkpoint may be downloaded as needed. Extracted embeddings are cached in `embeddings_cache/`. Models, scalers, figures, metrics, run summaries, and timestamped configuration copies are saved under `assets/`.

## Training

Evaluating an independent dataset can be done using the evaluate.py script.
```bash
python evaluate.py --positive-csv "./path/to/your/positive/test/set.csv" --negative-csv "./path/to/your/negative/test/set.csv"
```