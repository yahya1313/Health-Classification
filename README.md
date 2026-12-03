# Health Indicators Classification Project

## Team Members

1. **Mohamed Abdelhamid Mohamed** — Student ID: `2024036796`
2. **Yehia Mamdouh Mahmoud** — Student ID: `2024301376`

## Project Description

This project applies Machine Learning classification algorithms to two health-related datasets:

- Diabetes Health Indicators Dataset (`diabetes_binary_health.csv`)
- Heart Disease Dataset (`heart_disease_uci.csv`)

The project includes data cleaning, preprocessing, model training, hyperparameter tuning, and performance evaluation.

The following Machine Learning algorithms are used:

- Logistic Regression
- Random Forest
- Linear Support Vector Machine (Linear SVM)

## Project Files

Make sure the following files are in the same project folder:

- `health_project_beginner_no_functions.py`
- `diabetes_binary_health_indicators_BRFSS2015.csv`
- `heart_disease_uci.csv`

## Requirements

Install Python 3 and the required libraries.

Run this command in the terminal:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

## How to Run the Code

1. Download or clone the project folder.
2. Place both CSV dataset files in the same folder as the Python script.
3. Open the project folder in VS Code, PyCharm, or a terminal.
4. Install the required libraries using the command above.
5. Run the Python script:

```bash
python health_project_beginner_no_functions.py
```

6. The script will clean and preprocess the datasets, train the machine learning models, and evaluate their performance.

## Output

The generated results are saved in the `project_outputs` folder, including:

- Cleaned datasets.
- Model evaluation metrics.
- Confusion matrices.
- Model comparison results and charts.

## Notes

- Make sure the CSV filenames match the names specified in the Python script.
- Run the script from the project folder.
- The cleaned datasets are generated before model training and are then used by the models.
