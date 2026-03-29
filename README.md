# M8PETase

AI-guided engineering workflow for developing an alkaline-stable, high-activity PETase variant (`IsPETaseM8`) from a stabilized `M4` scaffold.

## Overview

This repository accompanies a two-stage protein engineering strategy designed to improve PET hydrolysis under high-alkaline conditions, where MHET accumulation inhibits catalysis.

- **Stage I: scaffold stabilization.** A structure-aware protein language model, `SaProt`, was fine-tuned with LoRA on alkaliphilic proteins and used to prioritize disulfide-bond designs that rigidify flexible regions susceptible to alkaline denaturation.
- **Stage II: activity optimization.** With the alkaline-stable `M6` scaffold established, an ensemble of protein language models (`ESM-1v`, `ESM-2`, and `SaProt`) was used to rank second-shell active-site mutations and identify synergistic combinations.

This stepwise strategy produced `IsPETaseM8` (`M6-S207T/I208V`), a variant that retains high stability while achieving markedly improved PET hydrolysis at `pH 10` and `50 °C`.

## Key Results

- `M6` (`N233C/S282C`) increases melting temperature by about `14 °C` relative to `M4` and preserves strong activity in alkaline conditions.
- Five beneficial second-shell mutations were identified: `E204Q`, `S207T`, `I208V`, `G235A`, and `S236T`.
- `M8` double-mutant combinations show frequent positive epistasis.
- The best variant, `IsPETaseM8`, shows a `Tm` improvement of about `16 °C` over `M4` and releases about `26.5 mM` total hydrolysis products at `pH 10` and `50 °C`.

## Repository Layout

- `script/training.py`: main training entry for model fine-tuning.
- `script/mutation_zeroshot.py`: zero-shot mutation scoring and benchmark evaluation.
- `script/generate_lmdb.py`: utilities for converting datasets into LMDB format.
- `model/saprot/`: SaProt model implementations and task-specific wrappers.
- `model/weight/`: model weight metadata and related notes.
- `result/M8PETase_analysis/`: analysis outputs for the M8PETase study.
- `environment.yml`: exported Conda environment for reproducing the software stack.

## Environment

Create the Conda environment with:

```bash
conda env create -f environment.yml
conda activate M8petase
```

## Typical Usage

### 1. Fine-tune or train a model

```bash
python script/training.py -c <config.yaml>
```

### 2. Run zero-shot mutation scoring

```bash
python script/mutation_zeroshot.py -c <config.yaml>
```

### 3. Build LMDB datasets

Use the helpers in `script/generate_lmdb.py` to convert prepared `jsonl` data into LMDB format for downstream training or evaluation.


## Notes

- This repository is focused on model code, scoring scripts, data preparation, and analysis assets.
