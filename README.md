# ISDKAN-DBP

ISDKAN-DBP is a DNA-binding protein prediction framework that combines frozen ProtT5 and ProTrek protein representations with a wavelet-based Kolmogorov–Arnold network (wav-KAN) classifier. It uses a supervised teacher followed by successive generations of self-distilled students. The final prediction is obtained by averaging the two students' predicted probabilities with equal weights.

This repository provides the pipeline for embedding extraction, cross-validation, teacher–student training, evaluation, and generation of model artifacts and performance summaries. It also includes DBP-Bench, a unified, non-redundant benchmark with natural and sequence-length-matched evaluation tiers.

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
├── ProTrek/                            # External ProTrek repository
├── config.py                           # Run config
├── datasets/                           # DBP-Bench datasets
    ├── dbp_bench_natural/
    └── dbp_bench_matched/
├── assets/                             # Trained models and fitted scalers
├── embeddings_cache/                   # Cached protein embeddings
├── evaluate.py                         # Independent evaluation script
├── main.py                             # Main training pipeline
└── requirements.txt                    # Dependencies
```

## Datasets

The `datasets/` directory contains both DBP-Bench dataset tiers: 

- `dbp_bench_natural/`
- `dbp_bench_matched/`

Each tier provides separate CSV files for positive and negative examples in the training and independent-test splits. Positive examples are DNA-binding proteins, and negative examples are non-DNA-binding proteins.

Each tier also includes a `per_source_files/` directory containing files organized by source dataset.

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

The pipeline extracts protein embeddings and trains the downstream classifiers while keeping the protein language model encoders frozen. Training consists of supervised teacher training followed by sequential student generations using self-distillation.

Extracted embeddings are cached in `embeddings_cache/`. Generated artifacts like trained models, fitted scalers, evaluation metrics, figures and run summaries are saved under `assets/`.


## Evaluation

Use `evaluate.py` to evaluate the trained model on an independent dataset:

```bash
python evaluate.py \
    --positive-csv "./path/to/your/positive/test/set.csv" \
    --negative-csv "./path/to/your/negative/test/set.csv"
```

## Trained models and scalers

The `assets/` directory contains two ZIP archives with the trained model artifacts and fitted scalers:

- `assets(dbp-bench-natural).zip`: Contains models and scalers trained using the DBP-Bench natural training dataset.
- `assets(dbp-bench-matched).zip`: Contains models and scalers trained using the DBP-Bench sequence-length-matched training dataset.

To use the trained models directly on a new dataset without retraining, extract the contents of the desired ZIP archive into the `assets/` directory.

**For the scalers and models trained on dbp-bench-natural:**
```bash
unzip "assets/assets(dbp-bench-natural).zip" -d assets/
```

**For the scalers and models trained on dbp-bench-matched:**
```bash
unzip "assets/assets(dbp-bench-matched).zip" -d assets/
```
After extraction, the trained models and their corresponding fitted scalers will be available under `assets/` and can be used for prediction on new datasets.


## Acknowledgments

We acknowledge the developers of ProtT5 and ProTrek for providing the pretrained protein language models used in this work.

We also acknowledge the authors of the source datasets incorporated into DBP-Bench.


## Contact

**Image Adhikari** - [ia3494@rit.edu](mailto:ia3494@rit.edu) - Golisano College of Computing and Information Sciences Ph.D., Rochester Institute of Technology.

**Feng Cui (PI)** - [fxcsbi@rit.edu](mailto:fxcsbi@rit.edu) - Thomas H. Gosnell School of Life Sciences, Rochester Institute of Technology.

