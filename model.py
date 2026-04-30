import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
import pickle

# Load dataset
import os

print(os.listdir())  # check files in folder

data = pd.read_csv("Crop_recommendation.csv")

# Features and target
X = data.drop("label", axis=1)
y = data["label"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Models
dt_model = DecisionTreeClassifier()
rf_model = RandomForestClassifier()

# Train
dt_model.fit(X_train, y_train)
rf_model.fit(X_train, y_train)

# Save models
pickle.dump(dt_model, open("dt_model.pkl", "wb"))
pickle.dump(rf_model, open("rf_model.pkl", "wb"))

print("Models trained and saved successfully!")