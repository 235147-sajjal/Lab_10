import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (confusion_matrix, precision_score,
                             recall_score, f1_score, roc_auc_score)

df = pd.read_csv("bank.csv", sep=";")

numeric = ["balance", "campaign"]
categorical = ["education", "marital"]
X = df[numeric + categorical]
y = df["y"].map({"no": 0, "yes": 1})

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y)

results = []

# Pehle depth 4, phir depth 8
for depth in [4, 8]:
    preprocessing = ColumnTransformer([
        ("numbers", StandardScaler(), numeric),
        ("categories", OneHotEncoder(handle_unknown="ignore"), categorical)
    ])
    tree = Pipeline([
        ("prepare", preprocessing),
        ("model", DecisionTreeClassifier(max_depth=depth, random_state=42))
    ])
    tree.fit(X_train, y_train)

    predicted = tree.predict(X_test)
    probability = tree.predict_proba(X_test)[:, 1]
    f1 = f1_score(y_test, predicted, zero_division=0)
    auc = roc_auc_score(y_test, probability)
    results.append((depth, f1, auc))

    print(f"\nDepth {depth}")
    print("Confusion matrix:")
    print(confusion_matrix(y_test, predicted))
    print(f"Precision: {precision_score(y_test, predicted, zero_division=0):.3f}")
    print(f"Recall: {recall_score(y_test, predicted, zero_division=0):.3f}")
    print(f"F1-score: {f1:.3f}")
    print(f"ROC-AUC: {auc:.3f}")

# Comparison table
print("\ndepth | F1-score | ROC-AUC")
for depth, f1, auc in results:
    print(f"{depth:<5} | {f1:<8.3f} | {auc:.3f}")

if results[0][1] > results[1][1]:
    print("\nDepth 4 has the better test F1-score.")
elif results[1][1] > results[0][1]:
    print("\nDepth 8 has the better test F1-score.")
else:
    print("\nBoth depths have the same test F1-score.")