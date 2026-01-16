import pandas as pd
import pickle
from sklearn.linear_model import LogisticRegression

# Load dataset
df = pd.read_csv("salary_data.csv")

X = df[['Experience', 'Age', 'Education']]
y = df['Salary']

# Train model
model = LogisticRegression()
model.fit(X, y)

# Save model
pickle.dump(model, open("salary_model.pkl", "wb"))

print("Salary prediction model saved successfully")

