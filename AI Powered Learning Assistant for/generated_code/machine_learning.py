# Dependencies:
# scikit-learn (sklearn): A comprehensive library for machine learning in Python.
# pandas: A powerful library for data manipulation and analysis, especially with tabular data.
# numpy: The fundamental package for numerical computation in Python.

# Import necessary libraries
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# --- 1. Load the Dataset ---
# The Iris dataset is a classic and widely used dataset for classification tasks.
# It contains measurements for 150 iris flowers from three different species.
# Each flower has four features: sepal length, sepal width, petal length, and petal width.
print("--- Loading Dataset ---")
iris = load_iris()

# --- 2. Prepare the Data ---
# X (features): These are the input variables that the model will use to make predictions.
# In the Iris dataset, these are the sepal and petal measurements.
X = iris.data

# y (target/labels): This is the output variable that the model will try to predict.
# In the Iris dataset, these are the species of the iris flowers (0, 1, or 2).
y = iris.target

# Optional: Convert the data into a Pandas DataFrame for better readability and inspection.
# This step is very common in real-world ML projects.
df = pd.DataFrame(data=X, columns=iris.feature_names)
df['species'] = y # Add the target variable to the DataFrame

print("\n--- Dataset Head (First 5 Rows) ---")
# Display the first 5 rows of the DataFrame to get a glimpse of the data structure.
print(df.head())

print("\n--- Dataset