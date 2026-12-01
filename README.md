
# Malware Behaviour Classification System

A machine learning-based cybersecurity application for classifying
malware families using dynamic Windows API-call sequences.

The project combines exploratory data analysis, sequential feature
engineering, machine learning, hyperparameter optimisation and an
interactive multi-page Streamlit application.

## 1. Project Information

| Information | Details |
|---|---|
| Student ID | 00017914 |
| University | Westminster International University in Tashkent |
| Module | Machine Learning and Data Analytics |
| Coursework | Coursework 1 |
| Year | 2026 |
| Programming Language | Python |
| Final Model | Extra Trees Classifier |
| Application Framework | Streamlit |

## 2. Project Overview

Malware classification is an important cybersecurity task that helps
security analysts identify and understand malicious software behaviour.

Traditional signature-based approaches may struggle to identify
previously unseen malware variants. Machine learning provides an
alternative approach by identifying behavioural patterns from
collected execution traces.

This project investigates the effectiveness of machine learning
algorithms in classifying malware families based on Windows
API-call sequences.

### Project Objectives

- Perform exploratory data analysis on malware API-call sequences.
- Investigate class imbalance and behavioural characteristics.
- Identify duplicate samples and potential data leakage.
- Extract frequency-based, sequential and behavioural features.
- Train and compare multiple machine learning classifiers.
- Perform hyperparameter optimisation.
- Investigate and reduce model overfitting.
- Develop an interactive Streamlit classification application.

## 3. Dataset

The project uses the Malware API Call Classification Dataset.

Original repository:

https://github.com/ocatak/malware_api_class

The dataset contains dynamic Windows API-call sequences collected
from malware execution traces.

### Dataset Characteristics

| Characteristic | Value |
|---|---:|
| Original samples | 7,107 |
| Cleaned samples | 6,485 |
| Removed samples | 622 |
| Malware families | 8 |
| Final training samples | 5,188 |
| Final testing samples | 1,297 |
| Training proportion | 80% |
| Testing proportion | 20% |

### Malware Family Distribution

| Malware Family | Before Cleaning | After Cleaning |
|---|---:|---:|
| Adware | 379 | 260 |
| Backdoor | 1,001 | 929 |
| Downloader | 1,001 | 913 |
| Dropper | 891 | 835 |
| Spyware | 832 | 781 |
| Trojan | 1,001 | 963 |
| Virus | 1,001 | 880 |
| Worms | 1,001 | 924 |
| Total | 7,107 | 6,485 |

The dataset contains malware samples only. Therefore, the project
addresses multi-class malware family classification rather than
binary malware detection.

## 4. Data Preprocessing

The original dataset was processed using memory-efficient,
line-by-line file reading due to its large uncompressed size.

The preprocessing pipeline included:

1. Loading malware labels and API-call sequences.
2. Checking sample counts and missing values.
3. Analysing malware family distribution.
4. Investigating API-call sequence lengths.
5. Generating SHA-256 sequence fingerprints.
6. Identifying duplicate sequences.
7. Removing groups with conflicting malware labels.
8. Retaining one sample from each remaining duplicate group.
9. Creating a stratified training and testing partition.

### Duplicate Detection

| Metric | Value |
|---|---:|
| Original samples | 7,107 |
| Unique sequence fingerprints | 6,518 |
| Duplicate rows beyond the first occurrence | 589 |
| Conflicting label groups | 33 |
| Total removed samples | 622 |
| Overlapping hashes before cleaning | 122 |
| Overlapping hashes after cleaning | 0 |

Exact duplicate removal eliminated identical sequence overlap
between the final training and testing partitions.

However, near-duplicate sequences were not independently detected.

## 5. Feature Engineering

Several feature representations were investigated throughout
the machine learning experiments.

### API Unigrams

Represent the frequency of individual API calls within each
execution sequence.

### API Bigrams

Represent consecutive API-call pairs, allowing the model to
capture local sequential behaviour.

### Behavioural Features

Four behavioural characteristics were included in the final model:

- Total sequence length.
- Number of unique API calls.
- API diversity.
- Maximum API-call frequency.

### Feature Hashing

Feature hashing was used to create fixed-dimensional feature
representations without requiring a fitted vocabulary.

| Feature Category | Dimensions |
|---|---:|
| Hashed API unigrams | 1,024 |
| Hashed API bigrams | 8,192 |
| Behavioural features | 4 |
| Total | 9,220 |

### Feature Transformation

TF-IDF transformation was applied separately to unigram and
bigram features.

MaxAbsScaler was used to scale behavioural features while
preserving compatibility with sparse feature matrices.

Preprocessing and feature selection were incorporated into
scikit-learn pipelines to prevent information leakage during
cross-validation.

## 6. Machine Learning Models

The following classifiers were investigated:

- Dummy Classifier (baseline).
- Multinomial Naive Bayes.
- Logistic Regression.
- Linear Support Vector Machine.
- RBF Support Vector Machine.
- Random Forest.
- Extra Trees.

Model performance was evaluated using stratified five-fold
cross-validation.

Macro F1 was selected as the primary evaluation metric because
it gives equal importance to each malware family regardless
of class frequency.

### Evaluation Metrics

- Accuracy.
- Macro Precision.
- Macro Recall.
- Macro F1-score.
- Weighted F1-score.
- Confusion matrix.
- Training-validation performance gap.

## 7. Final Optimisation Results

Randomised hyperparameter search was conducted for the final
candidate classifiers.

| Model | Previous Validation F1 | Final Validation F1 |
|---|---:|---:|
| Logistic Regression | 63.73% | 63.40% |
| Random Forest | 62.18% | 64.18% |
| Extra Trees | 63.34% | 65.32% |

Extra Trees achieved the highest observed cross-validation
Macro F1-score and was selected as the final classifier.

The final optimisation included changes to feature representation
and hyperparameters. Therefore, performance improvements cannot
be attributed exclusively to hyperparameter tuning.

### Overfitting Analysis

| Model | Training F1 | Validation F1 | Overfitting Gap |
|---|---:|---:|---:|
| Logistic Regression | 91.96% | 63.40% | 28.56 pp |
| Random Forest | 98.93% | 64.18% | 34.75 pp |
| Extra Trees | 99.11% | 65.32% | 33.79 pp |

Although optimisation reduced the overfitting gap of the
ensemble classifiers, substantial overfitting remained.

## 8. Final Model

The selected model is an Extra Trees Classifier.

### Selected Hyperparameters

| Hyperparameter | Value |
|---|---|
| Number of estimators | 200 |
| Maximum depth | 50 |
| Minimum samples split | 10 |
| Minimum samples leaf | 1 |
| Maximum features | 0.1 |
| Class weight | None |
| Feature selection | All |
| Random state | 42 |

The final trained pipeline is exported using Joblib.

The model bundle contains:

- Trained preprocessing and classification pipeline.
- Unigram feature hasher.
- Bigram feature hasher.
- Behavioural feature configuration.
- Supported malware families.
- Selected hyperparameters.
- Model evaluation information.
- Scikit-learn version.

The final testing metrics are available in:

`results/final_test_results.csv`

Additional evaluation results are available through the
Streamlit Model Evaluation page.

## 9. Streamlit Application

The project includes an interactive five-page Streamlit
application.

### Home Page

- Project overview.
- Dataset information.
- Supported malware families.
- Key evaluation metrics.
- Final model comparison.

### Dataset and Exploratory Data Analysis

- Malware family distribution.
- Dataset cleaning statistics.
- API-call frequencies.
- Sequence length analysis.
- Training and testing distribution.

### Model Comparison

- Initial machine learning experiments.
- Cleaned dataset experiments.
- Feature engineering comparison.
- Hyperparameter optimisation.
- Overfitting analysis.

### Model Evaluation

- Final testing metrics.
- Classification report.
- Interactive confusion matrices.
- Learning curve analysis.
- Feature importance.
- Downloadable evaluation results.

### Malware Prediction

- Manual API-call sequence input.
- TXT file upload.
- Input sequence statistics.
- Predicted malware family.
- Estimated class probabilities.
- API-call frequency analysis.
- Downloadable prediction report.

The application analyses text-based API-call sequences.
It does not execute uploaded malware or executable files.

## 10. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Jupyter Notebook | Research and application development |
| NumPy | Numerical operations |
| Pandas | Data manipulation |
| SciPy | Sparse feature matrices |
| Scikit-learn | Machine learning |
| Matplotlib | Data visualisation |
| Seaborn | Statistical visualisation |
| Plotly | Interactive visualisation |
| Streamlit | Web application |
| Joblib | Model serialisation |
| Git and GitHub | Version control |

## 11. Project Structure

```text
17914_ml/
|
|-- malware_analysis.ipynb
|-- streamlit_application.ipynb
|
|-- app.py
|-- utils.py
|
|-- pages/
|   |-- 1_Dataset_and_EDA.py
|   |-- 2_Model_Comparison.py
|   |-- 3_Model_Evaluation.py
|   |-- 4_Malware_Prediction.py
|
|-- models/
|   |-- final_malware_model.pkl
|
|-- results/
|   |-- model_metadata.json
|   |-- final_test_results.csv
|   |-- final_performance.csv
|   |-- final_classification_report.csv
|   |-- final_confusion_matrix.csv
|   |-- final_confusion_matrix_normalised.csv
|   |-- final_optimisation_results.csv
|   |-- optimisation_comparison.csv
|   |-- learning_curve.csv
|   |-- final_feature_importance.csv
|   |-- feature_category_importance.csv
|   |-- application_test_results.csv
|   |-- ...
|
|-- .streamlit/
|   |-- config.toml
|
|-- requirements.txt
|-- .gitignore
|-- LICENSE
|-- README.md
```

The original API-call dataset and local virtual environment
are excluded from version control.

## 12. Installation and Setup

### Clone the Repository

```bash
git clone https://github.com/00017914/17914_ml.git
cd 17914_ml
```

### Create a Virtual Environment

```bash
python -m venv venv
```

### Activate the Virtual Environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

Linux or macOS:

```bash
source venv/bin/activate
```

### Install Application Dependencies

```bash
python -m pip install -r requirements.txt
```

### Run the Application

Ensure that the trained model and exported results are
available in their respective directories.

```bash
python -m streamlit run app.py
```

Open the application in a web browser:

http://localhost:8501

The original raw dataset is not required to run the
Streamlit application.

## 13. Reproducing the Machine Learning Experiments

To reproduce the complete machine learning workflow:

1. Obtain the original dataset from its source repository.
2. Extract `all_analysis_data.txt`.
3. Place the API-call file in the project root directory.
4. Place the corresponding label file in the project root
   directory using the filename `labels (1).csv`.
5. Install the notebook dependencies.
6. Open `malware_analysis.ipynb`.
7. Execute the notebook cells in sequential order.
8. Verify the generated model and evaluation results.
9. Open `streamlit_application.ipynb`.
10. Execute the application generation and testing cells.

The original dataset is approximately 2 GB when extracted.

Feature extraction and hyperparameter optimisation may require
significant processing time and available memory.

Random state 42 was used for relevant model training,
dataset splitting and cross-validation procedures.

## 14. Application Testing

The application development notebook includes:

- Python syntax validation.
- Model loading tests.
- Feature dimension verification.
- Prediction integration tests.
- Probability distribution validation.
- Empty input handling tests.
- Automated Streamlit page execution tests.

Application testing results are exported to:

`results/application_test_results.csv`

## 15. Limitations

The following limitations should be considered:

- The dataset contains no benign software samples.
- The model cannot distinguish benign software from malware.
- Predictions are restricted to eight known malware families.
- Significant training-validation performance gaps remain.
- Near-duplicate sequences were not independently detected.
- Feature hashing may introduce collisions.
- Bigrams capture local rather than long-term dependencies.
- Estimated class probabilities have not been calibrated.
- Short or incomplete API-call sequences may produce
  unreliable predictions.
- The final dataset was derived from previously explored data
  rather than an independently collected external test dataset.

The application is an educational prototype and should not
replace professional malware analysis tools.

## 16. Future Improvements

Potential future improvements include:

- Incorporating benign software samples.
- Detecting previously unseen malware families.
- Investigating near-duplicate malware samples.
- Collecting additional malware execution traces.
- Exploring longer API-call n-grams.
- Investigating deep learning sequence models.
- Applying probability calibration.
- Performing external dataset validation.
- Improving model generalisation and computational efficiency.

## 17. License

The original project source code is intended to be released
under the MIT License. See the LICENSE file for details.

The original dataset remains subject to its own licensing
and attribution requirements.

## 18. Acknowledgements

The malware API-call dataset and its original contributors
are acknowledged through the following repository:

https://github.com/ocatak/malware_api_class

This project was developed for the Machine Learning and Data
Analytics coursework at Westminster International University
in Tashkent.

## Disclaimer

This project is intended exclusively for educational and
research purposes. It does not execute malware and is not
designed to replace production cybersecurity solutions.