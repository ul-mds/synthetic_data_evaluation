# Evaluating Synthetic Data Fidelity and Utility for Reliable Machine Learning in Healthcare

## 1. Overview
This repository contains the code used for the article: 
> **"Evaluating Synthetic Data Fidelity and Utility for Reliable Machine Learning in Healthcare"**

It encompasses all experiments presented in the paper.

Within three consecutive experiments we explore the fidelity and utility of synthetic data in the medical domain, using the **PIMA Indians Diabetes Dataset**. Particularly the influence of statistical similarity metrics in that regarded is investigated.

*Note*: We do not include code used for visualization, tests or explorational analysis.

---

## 2. Installation

Start by cloning the git repository to your machine. 
```bash
git clone https://github.com/ul-mds/synthetic_data_evaluation.git
```
Or simply download the code.

```bash
# Go to directory.
cd synthetic_data_evaluation
```

Choose one option to install the package. 

---
### 2.1. Option A: venv (recommended)
```bash
# You need to have Python >= 3.10 installed.
python -m venv .venv
```
```bash
# Linux/macOS:
source .venv/bin/activate

# Windows (use CMD)
.\.venv\Scripts\activate.bat
```
```bash
# Upgrade pip (if needed)
python -m pip install --upgrade pip

# Install package (-e for editable mode)
pip install -e . 
```
The direct dependencies are pinned in `pyproject.toml` and can be installed as described above. 
The full environment of the paper run, including all transitive dependencies is listed in `requirements-lock.txt`:

```bash
pip install -r requirements-lock.txt
pip install -e . --no-deps
```

Note that the latter was created on Linux (Ubuntu 24.04.3 LTS, Python 3.12, torch 2.9.0 with CUDA 12.8) and contains Linux based CUDA packages (`nvidia-*` and `triton`). Other OS platforms cannot install these and should refer to `pip install -e .`, followed by manual installation of PyTorch, as described in 2.2.

---
### 2.1. Option B: Conda (alternative)

```bash
# Create conda environment
conda create -n synthetic_data_evaluation python=3.12.4 

# Activate environment
conda activate synthetic_data_evaluation

# Upgrade pip
python -m pip install --upgrade pip

# Install package
pip install -e .
```
---
### 2.2. Install CUDA

This project uses CUDA to accelerate generative model training. The following steps are not necessary, but highly recommended if you aim to run larger scale experiments. 

#### Check CUDA version. 

```bash
# CMD
nvidia-smi

# Expected Output
+-----------------------------------------------------------------------------+
| NVIDIA-SMI xxx.xx.xx   Driver Version: xxx.xx.xx   CUDA Version: 12.X <--   |
+-----------------------------------------------------------------------------+
```
If you notice CUDA is not installed. Please refer to the CUDA documentation `https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html`-

#### Install PyTorch with CUDA support. 
```bash
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu12X
```
Get your specific version from https://pytorch.org/get-started/locally/. 

---

## 3. Run Experiments

### 3.1. Experiments
You can run all experiments (three) shown in the paper. 

| Experiment | Description |
|-------------|--------------|
| **Experiment 1** | Initial optimization of preprocessing strategy and classifier parameters. |
| **Experiment 2** | Training of generative models and subsequent evaluation of the correlation between statistical similarity and predictive performance.|
| **Experiment 3** | Evaluation of synthetic data utility using varying data sizes.|

---

### 3.2. Configs 

We preconfigures two sets of configurations: 


**Minimal working example:** You can use these configs to check reproducability.

- configs/minimal/exp1_initial_optimization.py
- configs/minimal/exp2_correlation_evaluation.py
- configs/minimal/exp3_utility_evaluation.py

Note: These are the default paths, so you don't need to explictly parse them. 

**Paper configs:** These are the configs used for the paper. 

- configs/paper/exp1_initial_optimization.py
- configs/paper/exp2_correlation_evaluation.py
- configs/paper/exp3_utility_evaluation.py

Note: Using paper configs will result in high computational demand.

---

### 3.3. Run
To run the experiments run: 
```bash
# Experiment 1. Minimal config.
python -m scripts.exp1_initial_optimization
# Experiment 1. Paper config. 
python -m scripts.exp1_initial_optimization --config configs/paper/exp1_initial_optimization.py

# Experiment 2. Minimal config.
python -m scripts.exp2_correlation_evaluation
# Experiment 2. Paper config. 
python -m scripts.exp2_correlation_evaluation --config configs/paper/exp2_correlation_evaluation.py

# Experiment 3. Minimal config.
python -m scripts.exp3_utility_evaluation
# Experiment 3. Paper config. 
python -m scripts.exp3_utility_evaluation --config configs/paper/exp3_utility_evaluation.py
```

**Output** is saved under
```bash
results/{minimal, paper}/
```
with subfolders for each experiment. 

**Statistical analysis** (after Experiments 2 and 3). Output is saved under `results/paper/stats/`:
```bash
# Confidence intervals for AUROC and fidelity, variance components, association experiment
python -m scripts.statistical_analysis --results_dir results/paper/
# Outcome prevalence of real and synthetic data per partition
python -m scripts.outcome_prevalence --results_dir results/paper/
```

### 3.4. Check reproducibility (minimal example)
The reference output to assert reproducibility can be found under `results/minimal/`.
The logger appends to existing files. Move the results and run the experiments:

```bash
mv results/minimal results/minimal_reference
python -m scripts.exp1_initial_optimization
python -m scripts.exp2_correlation_evaluation
python -m scripts.exp3_utility_evaluation
```

Results can then be compared. 
Some columns are not deterministic and ignored by the below scripts:
    - fit times 
    - `priv_dcr` in `clf_performance.csv` (not reported in the manuscript)

Remaining files should print `OK`.
Diffs are printed using `DIFF`.

Paste the following script into your terminal: 
```bash
python - <<'EOF'
import glob
import pandas as pd

# Not deterministic:
ignore = ["mean_fit_time", "std_fit_time", "mean_score_time", "std_score_time", "priv_dcr"]

for ref in sorted(glob.glob("results/minimal_reference/**/*.csv", recursive=True)):
    new = ref.replace("minimal_reference", "minimal")
    a = pd.read_csv(ref).drop(columns=ignore, errors="ignore")
    b = pd.read_csv(new).drop(columns=ignore, errors="ignore")
    if a.equals(b):
        print("OK  ", new)
    else:
        max_diff = (a.select_dtypes("number") - b.select_dtypes("number")).abs().max().max()
        print(f"DIFF {new} (max abs diff: {max_diff:.2e})")
EOF
```

Generative model training is only bitwise reproducible when using the same torch/CUDA versions and GPU. 

Using different hardware might change results marginally. Therefore, the maximum difference is printed when results differ.

## 4. Reproducibility Notes

This project uses CUDA to accelerate generative model training.

### **Important** 
---
This inflicts reproducability issues when using different CUDA or torch versions.

**Versions used for the Paper**: 

- CUDA: 12.8
- torch: 2.9.0 (+cu128)
- (torchvision): 0.24.0

## 5. Paper Results 

Due to GitHub file size constraints, the complete results of the paper configuration run are not included in this repository.

If you are intereseted in accessing all results, trained models and figures, please contact us.
