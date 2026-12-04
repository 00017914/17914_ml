# Malware Family Classification Using Machine Learning

A machine learning coursework project that classifies malware into eight families using sequences of Windows API calls. The project includes exploratory data analysis, data cleaning, feature engineering, model training, hyperparameter optimisation, evaluation and an interactive multi-page Streamlit application.

## Project objectives

- Explore malware API call patterns and behavioural characteristics.
- Prepare a clean, reproducible dataset and extract numerical features from API sequences.
- Compare multiple classification algorithms and select a model using validation performance.
- Evaluate generalisation on held-out test data and identify difficult malware families.
- Provide an interactive interface for data exploration, training, prediction and evaluation.

## Dataset

The project uses the [Malware API Classification dataset](https://github.com/ocatak/malware_api_class) published by the `ocatak` GitHub account.

The eight malware families are Adware, Backdoor, Downloader, Dropper, Spyware, Trojan, Virus and Worms.

Download and extract the dataset into the project root. The deployment notebook expects:

| File | Description |
| --- | --- |
| `all_analysis_data.txt` | One space-separated API call sequence per line |
| `labels (1).csv` | One malware family label per row, without a header |

The trace and label files must contain the same number of records in matching order. If the downloaded labels file has a different name, rename it to `labels (1).csv` or update the notebook paths. No executable malware is required.

## Methodology

The following describes the validation-based workflow used by the deployment notebook.

### A–B. Data loading and exploratory data analysis

The dataset is inspected for missing labels, class imbalance, sequence length distributions, outliers, skewness and correlations between behavioural features. API frequency analysis uses training traces only.

### C. Data preparation

Empty sequences and missing labels are removed. Identical traces with conflicting labels are excluded, and remaining exact duplicates are reduced to one representative per trace.

The cleaned dataset is split using stratified sampling and random seed 42:

| Subset | Proportion | Purpose |
| --- | ---: | --- |
| Training | 70% | Fit models and preprocessing |
| Validation | 15% | Compare models and tune hyperparameters |
| Testing | 15% | Independent final evaluation |

Feature engineering produces 9,221 numerical features:

| Feature group | Dimensions |
| --- | ---: |
| Hashed API unigrams | 1,024 |
| Hashed API bigrams | 8,192 |
| Behavioural features | 5 |

The behavioural features are sequence length, unique API count, API diversity, repetition ratio and maximum API frequency. Sparse matrices reduce memory usage. The default pipeline applies `log1p` to count-based behavioural features, TF-IDF to API features and MaxAbsScaler to behavioural features. Fitted preprocessing is learned from training data rather than test data.

### D. Model training and optimisation

| Model | Hyperparameters investigated |
| --- | --- |
| Majority-class baseline | Most frequent class |
| Multinomial Naive Bayes | Alpha: 0.01, 0.1 |
| Logistic Regression | C: 0.1, 10 |
| Linear SVM | C: 0.1, 10 |
| Extra Trees | Maximum depth: 25, unrestricted; minimum leaf size: 1, 2 |

Default configurations are compared with tuned configurations using validation Macro F1. The best configuration is retained for each algorithm. The final model is selected using validation results only, and selected configurations are refitted on the combined training and validation subsets before testing.

### E. Evaluation

Evaluation includes accuracy, macro precision, macro recall, Macro F1, per-family classification reports, raw and normalised confusion matrices, development-stage comparisons and classification difficulty analysis. Macro F1 gives equal weight to each malware family.

The earlier validation-based experiment selected Extra Trees, with validation accuracy of 63.72% and Macro F1 of 65.63%. Its training F1 of 100% indicates a substantial generalisation gap. These are historical validation results, not final test scores; the application calculates current results dynamically.

## F. Streamlit deployment

The **Malware Behaviour Lab** application reuses the notebook-based workflow and visualisations.

| Page | Functionality |
| --- | --- |
| Home | Project overview and navigation |
| Data exploration | Dataset statistics, family filters and EDA graphs |
| Data preparation | Cleaning, stratified splitting, feature engineering and configurable transformations |
| Model training | Default models, optional hyperparameter optimisation and validation/test comparisons |
| Malware prediction | Sample or custom API sequences and model selection |
| Model evaluation | Confusion matrices, per-family metrics, difficulty analysis and CSV export |

Sidebar buttons and previous/next buttons provide navigation. Training results are retained in the current Streamlit session. Reloading the dataset or preparing it again requires retraining.

## Installation and usage

### 1. Clone the repository

```bash
git clone https://github.com/00017914/17914_ml.git
cd 17914_ml
```

Alternatively, open the existing project folder in VS Code.

### 2. Create a virtual environment (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

### 3. Install dependencies

```powershell
requirements.txt`, use `python -m pip install -r requirements.txt` instead.

### 4. Run the notebooks

Open `malware_analysis.ipynb` to explore the coursework experiments. Open `streamlit_deployment.ipynb` in VS Code or Jupyter, select the virtual environment as the kernel and run all cells in order from the project root. The deployment notebook generates `streamlit_engine.py` and `streamlit_app.py`.

### 5. Launch the application

```powershell
python -m streamlit run streamlit_app.py
```

Open [http://localhost:8501](http://localhost:8501). Load the dataset, prepare the features, train the models and then use prediction and evaluation pages.

### Example prediction input

```text
NtOpenFile NtReadFile NtReadFile NtClose
```

Other accepted examples include `RegOpenKeyExW RegQueryValueExW RegCloseKey` and `CreateFileW WriteFile CloseHandle`. These are illustrative sequences, not verified malware samples. Enter at least one space-separated API call. Predictions are restricted to the eight trained families.

## Project structure

```text
17914_ml/
├── malware_analysis.ipynb       # Main analysis notebook
├── streamlit_deployment.ipynb   # Application generation notebook
├── streamlit_app.py             # Generated Streamlit interface
├── streamlit_engine.py          # Generated analysis engine
├── all_analysis_data.txt        # Downloaded API traces
├── labels (1).csv               # Downloaded labels
├── requirements.txt             # Dependencies (if maintained)
├── LICENSE                      # Repository licence, if provided
└── README.md                    # Project documentation
```

## Limitations and future work

The models are limited to the dataset's eight known families. Overfitting, class imbalance, hash collisions and possible near-duplicate leakage may affect generalisation. Future work includes wider hyperparameter searches, cross-validation, longer API patterns, near-duplicate detection and evaluation on newer independent datasets.

## Ethical considerations

This project is intended for defensive cybersecurity research and education. Handle malware-related data responsibly and respect the dataset's licence. Do not execute malware samples outside an isolated environment. Predictions should support, not replace, professional judgement. The classifier is not a benign-versus-malicious detector and cannot reliably recognise unknown malware families.

## Reproducibility and licensing

The deployment workflow uses a fixed random seed, stratified splitting and explicit preprocessing and model configurations. Keep dependency versions and meaningful Git commits to support reproducibility. Avoid committing virtual environments, large raw datasets or generated model files unnecessarily.

See the repository's `LICENSE` file for the applicable project licence, if provided. The dataset is subject to its own upstream licensing terms.

## Reference

- [ocatak/malware_api_class — Malware API Classification dataset](https://github.com/ocatak/malware_api_class)
- [scikit-learn documentation](https://scikit-learn.org/stable/)
- [Streamlit documentation](https://docs.streamlit.io/)
