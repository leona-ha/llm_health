# Prevalence, Correlates, and Adverse Effects of Health-Related Large Language Model Use: Code and Synthetic Demo Data

This repository contains analysis code and study materials for the manuscript:

**Health-seeking with Large Language Models: Prevalence, Predictors, and Adverse Effects**

The original individual-level DigiHero and PSYMPACT datasets are not distributed with this repository because they contain sensitive health-related information and are subject to data protection restrictions. To support code review and partial reproducibility, the repository provides a script that creates fully synthetic demonstration datasets with the variable structures required by the notebooks.

The synthetic datasets are for code execution and review only. They do not contain real participant data and must not be used to reproduce, verify, or interpret the manuscript estimates.

---

## Repository structure

```text
.
├── code/
│   ├── DigiHero_Descriptives_&_LLM_Use.ipynb
│   ├── DigiHero_Regression_Sensitivity_Mediation.ipynb
│   ├── DigiHero_Stratified_Analyses.ipynb
│   ├── Psympact_Data_Preprocessing_And_Regression.ipynb
│   └── Sample_Comparison.ipynb
├── data/
│   └── demo/
│       ├── digihero_synthetic.csv
│       └── psympact_synthetic.csv
├── materials/
│   ├── LLM_Survey_DE.docx
│   └── LLM_Survey_EN.docx
├── results/
│   └── demo/
│       └── executed_notebooks/
├── scripts/
│   ├── make_synthetic_data.py
│   ├── run_demo_analysis.py
│   └── run_notebook_demo.py
├── requirements.txt
└── README.md
```

Only two synthetic input files are created by `scripts/make_synthetic_data.py`:

```text
data/demo/digihero_synthetic.csv
data/demo/psympact_synthetic.csv
```

---

## System requirements

The repository uses a standard Python scientific-computing environment.

### Operating systems

The code is expected to run on:

- macOS
- Linux
- Windows

The synthetic-data generator and demo scripts were tested with Python 3.13.5. The code should also work with Python 3.10 or later.

### Software dependencies

The required Python packages are listed in `requirements.txt`:

```text
numpy>=1.26
pandas>=2.2
scipy>=1.11
statsmodels>=0.14
patsy>=0.5
openpyxl>=3.1
jupyter>=1.0
ipykernel>=6.0
nbconvert>=7.0
nbclient>=0.10
nbformat>=5.10
```

The current tested package versions were:

```text
Python      3.13.5
pandas      2.2.3
numpy       2.3.5
scipy       1.17.0
statsmodels 0.14.6
patsy       1.0.2
openpyxl    3.1.5
nbclient    0.10.2
nbformat    5.10.4
```

### Hardware requirements

No non-standard hardware is required. A standard desktop or laptop computer with at least 4 GB RAM is sufficient for the synthetic demo workflow. The original full-cohort analyses may require more memory depending on local data size and notebook execution settings.

---

## Installation guide

From the repository root, create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate      # macOS/Linux
# .venv\Scripts\activate       # Windows PowerShell/CMD
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Typical installation time on a standard desktop or laptop computer is less than 5 minutes, depending on the Python environment and internet connection.

---

## Demo: generate synthetic data and execute the notebooks

### Step 1: Generate synthetic data

Run this command from the repository root:

```bash
python scripts/make_synthetic_data.py
```

Expected output:

```text
Synthetic datasets created.
  DigiHero:  data/demo/digihero_synthetic.csv (... rows, ... columns; sep=';')
  PSYMPACT:  data/demo/psympact_synthetic.csv (... rows, ... columns; sep=',')

Only these two synthetic CSV files are written by this script.
These files are synthetic demonstration data only and do not reproduce manuscript estimates.
```

Default synthetic sample sizes are:

```text
DigiHero:  3,000 rows
PSYMPACT:  1,500 rows
```

Alternative sample sizes can be generated with:

```bash
python scripts/make_synthetic_data.py --n-digihero 5000 --n-psympact 2500 --seed 123
```

Expected runtime for generating the synthetic datasets is less than 1 minute on a standard desktop or laptop computer.

### Step 2: Execute the notebooks on the synthetic data

Run:

```bash
python scripts/run_notebook_demo.py
```

This script executes the following notebooks:

```text
code/Psympact_Data_Preprocessing_And_Regression.ipynb
code/DigiHero_Descriptives_&_LLM_Use.ipynb
code/DigiHero_Regression_Sensitivity_Mediation.ipynb
code/DigiHero_Stratified_Analyses.ipynb
```

The PSYMPACT notebook is run with:

```text
data/demo/psympact_synthetic.csv
```

The three DigiHero notebooks are run with:

```text
data/demo/digihero_synthetic.csv
```

The script does not modify the original notebooks. Instead, it creates patched, executed notebook copies in:

```text
results/demo/executed_notebooks/
```

Expected output:

```text
Notebook demo completed successfully.
Executed notebooks:
  - results/demo/executed_notebooks/Psympact_Data_Preprocessing_And_Regression__synthetic_demo.ipynb
  - results/demo/executed_notebooks/DigiHero_Descriptives_&_LLM_Use__synthetic_demo.ipynb
  - results/demo/executed_notebooks/DigiHero_Regression_Sensitivity_Mediation__synthetic_demo.ipynb
  - results/demo/executed_notebooks/DigiHero_Stratified_Analyses__synthetic_demo.ipynb

These executed notebooks use synthetic demonstration data only and do not reproduce manuscript estimates.
```

Expected runtime depends on the local computer and notebook execution settings. On a standard desktop or laptop computer, the synthetic notebook demo is expected to run within approximately 5-15 minutes.



### Recommended robust path setup

A robust option is to use `pathlib` near the top of each notebook:

```python
from pathlib import Path

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "code" else Path.cwd()
```

Then set the cohort-specific input path as described below.

### DigiHero notebooks

Use this path in the DigiHero notebooks:

```python
DATA_PATH = PROJECT_ROOT / "data" / "demo" / "digihero_synthetic.csv"
```

This applies to:

```text
code/DigiHero_Descriptives_&_LLM_Use.ipynb
code/DigiHero_Regression_Sensitivity_Mediation.ipynb
code/DigiHero_Stratified_Analyses.ipynb
```

The DigiHero synthetic file is semicolon-separated. The data-loading line should therefore use:

```python
df = pd.read_csv(DATA_PATH, sep=";")
```

### PSYMPACT notebook

Use this path in the PSYMPACT notebook:

```python
DATA_PATH = PROJECT_ROOT / "data" / "demo" / "psympact_synthetic.csv"
```

This applies to:

```text
code/Psympact_Data_Preprocessing_And_Regression.ipynb
```

The PSYMPACT synthetic file is comma-separated. The data-loading line can therefore use the default separator:

```python
df = pd.read_csv(DATA_PATH)
```

### Notebook demo script behavior

The script `scripts/run_notebook_demo.py` automatically fills `DATA_PATH` for each notebook copy. It also fills `DATA_FILE` for backwards compatibility if a notebook still uses that variable name. The original notebooks in `code/` are not changed.

---

## Synthetic data structure

The synthetic generator was written to mimic the raw variable structures used by the notebooks.

### DigiHero synthetic dataset

`data/demo/digihero_synthetic.csv` is semicolon-separated and contains variables used across the DigiHero notebooks, including:

- sociodemographic variables;
- health and mental-health indicators;
- PHQ-4 and EQ-5D variables;
- general LLM use variables;
- health-related and emotional/mental-health-related LLM use variables;
- downstream consequences of LLM use;
- adverse-effect variables;
- subgroup and stratification variables used in the analyses.

### PSYMPACT synthetic dataset

`data/demo/psympact_synthetic.csv` is comma-separated and uses the raw `v_` variable names expected by the PSYMPACT preprocessing notebook. It contains the PSYMPACT columns required for the public demo workflow, including participant identifiers, sociodemographic variables, PHQ-9/GAD-7 items, EQ-5D usual activities, LLM-use variables, health-related LLM-use variables, downstream consequences, and adverse-effect items.

---

## Expected outputs from synthetic-data notebook runs

When the notebooks are run with the synthetic data, they should produce descriptive summaries, prevalence estimates, and model tables analogous to the original workflow.

Because the data are synthetic:

- numerical estimates will not match the manuscript;
- inferential results have no substantive meaning;
- logistic regression models may emit convergence, separation, or singular-matrix warnings, especially in small synthetic subgroups.

If a model fails because of sparse synthetic categories, regenerate larger synthetic datasets:

```bash
python scripts/make_synthetic_data.py --n-digihero 5000 --n-psympact 2500
```

or inspect the affected notebook cell when using the synthetic data only for code-path review.

---

## Reproduction instructions for authorized real data

Researchers with authorized access to the original DigiHero and PSYMPACT datasets can reproduce the manuscript analyses by placing the real input files in a local protected data directory and setting the notebook `DATA_PATH` variable to the corresponding local file.

For example:

```python
DATA_PATH = "/path/to/authorized/local/data/file.csv"
```

The public repository does not include the original individual-level datasets. The synthetic files are not substitutes for the real data and cannot reproduce the reported manuscript estimates.

---

## Nature Research checklist coverage

This repository provides:

- source code in the analysis notebooks and scripts;
- a script to generate small synthetic datasets for DigiHero and PSYMPACT;
- a notebook demo script that executes the PSYMPACT notebook with the PSYMPACT synthetic data and the DigiHero notebooks with the DigiHero synthetic data;
- a README with system requirements, installation instructions, demo instructions, expected outputs, expected runtimes, and instructions for use with synthetic or authorized real data;
- a `requirements.txt` file listing Python package dependencies.

---

## Citation

If you use this repository, please cite the corresponding manuscript:

> Herpertz, J., Hammelrath, L., Torous, J., Bonnin, G., Heim, P., Knaevelsrud, C., DigiHero Coauthors, Mikolajczyk, R., Kerber, A., & Opel, N. **Health-seeking with Large Language Models: Prevalence, Predictors, and Adverse Effects.**

A full citation, including journal, volume, pages, DOI, or preprint link, will be added upon publication.

---

## License

The source code in this repository, including files in `code/` and `scripts/`, is licensed under the MIT License. See `LICENSE`.

The documentation, survey materials, and synthetic demonstration datasets are licensed under the Creative Commons Attribution 4.0 International License (CC BY 4.0), unless otherwise stated.

The original individual-level DigiHero and PSYMPACT study datasets are not included in this repository and are not covered by these licenses. 