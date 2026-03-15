import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load dataset
data = pd.read_csv("data/rainfall.csv")

# Remove extra spaces in column names
data.columns = data.columns.str.strip()

# Features
X = data[['pressure','dewpoint','humidity','cloud','sunshine','winddirection','windspeed']]

# Target
y = data['rainfall']

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model
model = RandomForestClassifier(n_estimators=200)

model.fit(X_train, y_train)

# Accuracy
pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, pred))

# Save model
pickle.dump(model, open("model/model.pkl", "wb"))

print("Model saved successfully")