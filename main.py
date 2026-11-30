
# IRIS FLOWER CLASSIFICATION
# Step 1: Import Libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Step 2: Load Dataset

df = pd.read_csv("Iris.csv")

# Step 3: Display Dataset

print("IRIS FLOWER CLASSIFICATION")
print("--------------------------")

print("\nFirst 5 Records:")
print(df.head())

# Step 4: Dataset Information

print("\nDataset Information:")
print(df.info())

# Step 5: Check Missing Values

print("\nMissing Values:")
print(df.isnull().sum())

# Step 6: Check Species Count

print("\nSpecies Count:")
print(df["Species"].value_counts())

# Step 7: Dataset Statistics

print("\nStatistical Summary:")
print(df.describe())


# STEP 2: DATA VISUALIZATION

# Remove Id column
df = df.drop(columns=["Id"])

# 1. Species Count Graph
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Species")
plt.title("Count of Each Iris Species")
plt.xlabel("Flower Species")
plt.ylabel("Number of Flowers")
plt.show()


# 2. Petal Length vs Petal Width
plt.figure(figsize=(7, 5))
sns.scatterplot(
    data=df,
    x="PetalLengthCm",
    y="PetalWidthCm",
    hue="Species",
    s=70
)
plt.title("Petal Length vs Petal Width")
plt.xlabel("Petal Length (cm)")
plt.ylabel("Petal Width (cm)")
plt.show()


# 3. Sepal Length Comparison
plt.figure(figsize=(7, 5))
sns.boxplot(
    data=df,
    x="Species",
    y="SepalLengthCm"
)
plt.title("Sepal Length Comparison")
plt.xlabel("Flower Species")
plt.ylabel("Sepal Length (cm)")
plt.show()


# 4. Correlation Heatmap
plt.figure(figsize=(8, 6))

numeric_df = df.select_dtypes(include=np.number)

sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Heatmap")
plt.show()

print("\nData Visualization Completed Successfully!")


# STEP 3: DATA PREPARATION

from sklearn.model_selection import train_test_split

# Remove unnecessary Id column
df = df.drop(columns=["Id"], errors="ignore")

# Separate input features (X)
X = df.drop(columns=["Species"])

# Separate target variable (y)
y = df["Species"]

# Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Display dataset information
print("\nDATA PREPARATION")
print("----------------")

print("Total Dataset:", len(df))

print("Training Data:", len(X_train))
print("Testing Data:", len(X_test))

print("\nInput Features:")
print(X.columns.tolist())

print("\nTraining Target Shape:", y_train.shape)
print("Testing Target Shape:", y_test.shape)

print("\nData Preparation Completed Successfully!")


# STEP 4: TRAIN MACHINE LEARNING MODEL

from sklearn.ensemble import RandomForestClassifier

# Create Random Forest model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Train the model using training data
model.fit(X_train, y_train)

# Display training information
print("\nMACHINE LEARNING MODEL TRAINING")
print("--------------------------------")

print("Algorithm: Random Forest Classifier")
print("Number of Decision Trees: 100")

print("\nModel Training Completed Successfully!")

# Check training accuracy
train_accuracy = model.score(X_train, y_train)

print("Training Accuracy:", round(train_accuracy * 100, 2), "%")


# STEP 5: PREDICT IRIS FLOWER SPECIES

# Predict species using testing data
y_pred = model.predict(X_test)

print("\nIRIS FLOWER PREDICTIONS")
print("-----------------------")

# Display first 10 predictions
for i in range(10):
    print("Actual Species:", y_test.iloc[i])
    print("Predicted Species:", y_pred[i])
    print("-----------------------")

# Predict a new flower using custom measurements
new_flower = pd.DataFrame(
    [[5.1, 3.5, 1.4, 0.2]],
    columns=X.columns
)

prediction = model.predict(new_flower)

print("\nNEW FLOWER PREDICTION")
print("---------------------")
print("Flower Measurements:", new_flower.values.tolist())
print("Predicted Species:", prediction[0])

print("\nPrediction Completed Successfully!")


# STEP 6: MODEL EVALUATION

from sklearn.metrics import (
    accuracy_score,
    classification_report
)

# Calculate testing accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nMODEL EVALUATION")
print("----------------")

print("Testing Accuracy:",
      round(accuracy * 100, 2), "%")

# Calculate precision, recall and F1-score
print("\nClassification Report:")

print(classification_report(
    y_test,
    y_pred
))

print("Model Evaluation Completed Successfully!")


# STEP 7: CONFUSION MATRIX

from sklearn.metrics import confusion_matrix

# Calculate confusion matrix
cm = confusion_matrix(
    y_test,
    y_pred,
    labels=model.classes_
)

# Display confusion matrix
print("\nCONFUSION MATRIX")
print("----------------")
print(cm)

# Visualize confusion matrix
plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=model.classes_,
    yticklabels=model.classes_
)

plt.title("Iris Flower Classification - Confusion Matrix")
plt.xlabel("Predicted Species")
plt.ylabel("Actual Species")

plt.show()

print("\nConfusion Matrix Generated Successfully!")


