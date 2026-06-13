import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load dataset
data = pd.read_csv("transactions.csv")

X = data[["Amount", "Transaction_Type"]]
y = data["Fraud"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Predictions
predictions = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, predictions)

print("Credit Card Fraud Detection System")
print("Model Accuracy:", round(accuracy * 100, 2), "%")

# Custom prediction
amount = float(input("Enter transaction amount: "))
transaction_type = int(input("Enter transaction type (0=Normal, 1=Online): "))

result = model.predict([[amount, transaction_type]])

if result[0] == 1:
    print("Fraudulent Transaction Detected")
else:
    print("Legitimate Transaction")