import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (confusion_matrix, precision_score,
                             recall_score, f1_score, roc_auc_score)

# 1. Data load karo
df = pd.read_csv("bank.csv", sep=";")
print("Dataset rows:", len(df))

# 2. Inputs aur output
numeric = ["age", "balance"]
categorical = ["job", "housing"]
X = df[numeric + categorical]
y = df["y"].map({"no": 0, "yes": 1})

# 3. 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y)
print("Train/test rows:", len(X_train), "/", len(X_test))

# 4. Data ki tayyari
preprocessing = ColumnTransformer([
    ("numbers", StandardScaler(), numeric),
    ("categories", OneHotEncoder(handle_unknown="ignore"), categorical)
])

# 5. Pipeline banao aur train karo
knn = Pipeline([
    ("prepare", preprocessing),
    ("model", KNeighborsClassifier(n_neighbors=3))
])
knn.fit(X_train, y_train)

# 6. Prediction aur results
predicted = knn.predict(X_test)
probability = knn.predict_proba(X_test)[:, 1]

print("Confusion matrix:")
print(confusion_matrix(y_test, predicted))
print(f"Precision: {precision_score(y_test, predicted, zero_division=0):.3f}")
print(f"Recall: {recall_score(y_test, predicted, zero_division=0):.3f}")
print(f"F1-score: {f1_score(y_test, predicted, zero_division=0):.3f}")
print(f"ROC-AUC: {roc_auc_score(y_test, probability):.3f}")

print("\nFalse Positive: model predicted yes, but the customer did not subscribe, so a call may be wasted.")
print("False Negative: model predicted no, but the customer did subscribe, so the bank may miss this customer.")