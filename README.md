# Health Indicators Classification Project

## Project Overview

This project applies Machine Learning classification techniques to two healthcare datasets to analyze and predict health-related conditions.

The project covers the main stages of a Machine Learning workflow, including data cleaning, preprocessing, exploratory data analysis, model training, and performance evaluation.

## Team Members

1. **Mohamed Abdelhamid Mohamed**
2. **Yehia Mamdouh Mahmoud**

## Datasets

The project uses the following datasets:

- **Diabetes Health Indicators Dataset:** `diabetes_binary_health_indicators_BRFSS2015.csv`
- **Heart Disease Dataset:** `heart_disease_uci.csv`

## Machine Learning Algorithms

The project uses the following classification algorithms:

- Logistic Regression
- Random Forest
- Linear Support Vector Machine (Linear SVM)

## Project Workflow

1. Load the original datasets.
2. Explore the datasets and understand their features.
3. Clean and preprocess the data.
4. Prepare the cleaned datasets for Machine Learning.
5. Train classification models.
6. Evaluate model performance using appropriate metrics.
7. Compare the performance of the models.

## Technologies Used

- Python 3
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

## Project Files

| File | Description |
|---|---|
| `diabetes_binary_health.py` | Diabetes dataset processing and classification |
| `heart_disease.py` | Heart disease dataset processing and classification |
| `diabetes_binary_health_indicators_BRFSS2015.csv` | Original diabetes dataset |
| `heart_disease_uci.csv` | Original heart disease dataset |
| `heart_disease_cleaned.csv` | Cleaned heart disease dataset |
| `heart_outputs/` | Heart disease analysis outputs |

## Requirements

Install Python 3, then install the required libraries:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

## How to Run

1. Clone or download this repository.
2. Open the project folder in VS Code, PyCharm, or another Python IDE.
3. Install the required libraries.
4. Run the Python scripts:

```bash
python diabetes_binary_health.py
```

```bash
python heart_disease.py
```

5. The scripts will process the datasets, train the classification models, and generate evaluation results.

## Notes

- Keep the original CSV files in the project folder.
- Make sure the dataset filenames match those used in the Python scripts.
- The cleaned datasets are prepared before being used in model training.
- Results and generated files may be saved in output folders created by the scripts.
