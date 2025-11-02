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

## 4. Reproducibility Notes

This project uses CUDA to accelerate generative model training.

### **Important** 
---
This inflicts reproducability issues when using different CUDA or torch versions.

**Versions used for the Paper**: 

- CUDA: 12.8
- torch: 2.7.1
- (torchvision): 0.22.1
- (torchaudio): 2.7.1

## 5. Paper Results 

Due to GitHub file size constraints, the complete results of the paper configuration run are not included in this repository.

If you are intereseted in accessing all results, trained models and figures, please contact us at `sina.sadeghi@medizin.uni-leipzig.de`.