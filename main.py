import pandas as pd
import numpy as np

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns

# Sklearn
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

# Models
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

# Metrics
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Save model
import joblib

url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"

df = pd.read_csv(url)

print(df.head())

print(df.head())

print(df.info())

print(df.isnull().sum())

print(df.describe())

sns.countplot(x='Survived', data=df)
plt.show()


sns.countplot(x='Sex', hue='Survived', data=df)
plt.show()

sns.histplot(df['Age'], kde=True)
plt.show()

def feature_engineering(df):

    df = df.copy()

    # Fill missing values
    df['Age'] = df['Age'].fillna(df['Age'].median())

    df['Fare'] = df['Fare'].fillna(df['Fare'].median())

    df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

    # Extract title
    df['Title'] = df['Name'].str.extract(' ([A-Za-z]+)\.', expand=False)

    # Family size
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1

    # Alone or not
    df['IsAlone'] = (df['FamilySize'] == 1).astype(int)

    # Age groups
    df['AgeGroup'] = pd.cut(
        df['Age'],
        bins=[0, 12, 18, 35, 60, 100],
        labels=['Child', 'Teen', 'Adult', 'Middle', 'Senior']
    )

    # Drop unwanted columns
    df = df.drop(['PassengerId', 'Name', 'Ticket', 'Cabin'], axis=1)

    return df


df = feature_engineering(df)

X = df.drop('Survived', axis=1)

y = df['Survived']


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print(X_train.shape)
print(X_test.shape)

num_cols = ['Age', 'Fare', 'SibSp', 'Parch', 'FamilySize']

cat_cols = ['Sex', 'Embarked', 'Title', 'AgeGroup']

preprocessor = ColumnTransformer([

    ('num', Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ]), num_cols),

    ('cat', Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore'))
    ]), cat_cols)

])

models = {

    'Logistic Regression':
        LogisticRegression(max_iter=1000),

    'Random Forest':
        RandomForestClassifier(random_state=42),

    'Gradient Boosting':
        GradientBoostingClassifier(random_state=42)
}

results = []

for name, clf in models.items():

    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', clf)
    ])

    # Train
    pipeline.fit(X_train, y_train)

    # Predict
    y_pred = pipeline.predict(X_test)

    # Accuracy
    acc = accuracy_score(y_test, y_pred)

    results.append({
        'Model': name,
        'Accuracy': acc
    })

    print("\n", name)
    print("Accuracy:", acc)

    print(classification_report(y_test, y_pred))

results_df = pd.DataFrame(results)

print(results_df)

best_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(random_state=42))
])

best_pipeline.fit(X_train, y_train)

y_pred = best_pipeline.predict(X_test)

cm = confusion_matrix(y_test, y_pred)

sns.heatmap(cm, annot=True, fmt='d')

plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.show()

pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(random_state=42))
])

param_grid = {

    'classifier__n_estimators': [100, 200],

    'classifier__max_depth': [5, 10, None],

    'classifier__min_samples_split': [2, 5]
}

grid_search = GridSearchCV(
    pipeline,
    param_grid,
    cv=5,
    scoring='accuracy'
)

grid_search.fit(X_train, y_train)

print("Best Parameters:")
print(grid_search.best_params_)

print("Best Score:")
print(grid_search.best_score_)

best_model = grid_search.best_estimator_

y_pred = best_model.predict(X_test)

print("Final Accuracy:")
print(accuracy_score(y_test, y_pred))

joblib.dump(best_model, "titanic_model.pkl")

loaded_model = joblib.load("titanic_model.pkl")

sample = X_test.iloc[:5]

prediction = loaded_model.predict(sample)

print(prediction)
