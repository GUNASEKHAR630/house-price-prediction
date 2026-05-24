# Titanic Survival Prediction using Machine Learning

This project predicts whether a passenger survived the Titanic disaster using Machine Learning techniques in Python. The project covers the complete Machine Learning workflow including data preprocessing, feature engineering, model training, hyperparameter tuning, and evaluation.

## Features
- Data Cleaning and Preprocessing
- Handling Missing Values
- Feature Engineering
- Encoding Categorical Variables
- Feature Scaling
- Train-Test Split
- Random Forest Classification
- Hyperparameter Tuning using GridSearchCV
- Model Evaluation using Confusion Matrix and Accuracy Score
- Data Visualization using Matplotlib and Seaborn

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn

## Machine Learning Concepts Used
- Pipeline
- ColumnTransformer
- SimpleImputer
- StandardScaler
- OneHotEncoder
- RandomForestClassifier
- GridSearchCV
- Confusion Matrix

## Dataset
The project uses the Titanic dataset containing passenger details such as:
- Age
- Gender
- Fare
- Passenger Class
- Embarked Location
- Family Details

Target Variable:
- Survived (0 = No, 1 = Yes)

## Project Workflow
1. Load Dataset
2. Perform Data Cleaning
3. Handle Missing Values
4. Encode Categorical Features
5. Scale Numerical Features
6. Split Dataset into Training and Testing Data
7. Train Random Forest Model
8. Tune Hyperparameters using GridSearchCV
9. Evaluate Model Performance
10. Visualize Results

## Output
The model predicts passenger survival and displays evaluation metrics including:
- Accuracy Score
- Confusion Matrix
- Best Hyperparameters

## How to Run

Install required libraries:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
