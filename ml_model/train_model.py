import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import joblib

# Step 1: Create Dataset (manual small dataset)
data = {
    "Age": [25, 45, 30, 35, 50, 23, 40, 60],
    "MonthlyCharges": [2000, 5000, 3000, 4000, 7000, 1500, 4500, 8000],
    "ContractType": [0, 1, 0, 1, 1, 0, 1, 1],  # 0 = Monthly, 1 = Yearly
    "Churn": [1, 0, 1, 0, 0, 1, 0, 0]
}

df = pd.DataFrame(data)

print("Columns:", df.columns)  # Debug check

# Step 2: Split features and target
X = df.drop("Churn", axis=1)
y = df["Churn"]

# Step 3: Train/Test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Step 4: Train model
model = LogisticRegression()
model.fit(X_train, y_train)

# Step 5: Save model
joblib.dump(model, "model.pkl")

print("Model trained and saved successfully!")