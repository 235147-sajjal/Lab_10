import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (confusion_matrix, precision_score,
                             recall_score, f1_score, roc_auc_score)

df = pd.read_csv("bank.csv", sep=";")

numeric = ["age", "balance", "campaign", "previous"]
categorical = ["job", "education", "housing", "loan"]
X = df[numeric + categorical]
y = df["y"].map({"no": 0, "yes": 1})

# Pehle 20% test alag karo
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y)

# Baqi 80% ka 25% = total ka 20% (validation)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp)

print("Train/validation/test rows:", len(X_train), len(X_val), len(X_test))

# 6 models
candidates = []
for k in [3, 5, 9]:
    candidates.append((f"KNN (n_neighbors={k})",
                       KNeighborsClassifier(n_neighbors=k)))
for d in [3, 5, 8]:
    candidates.append((f"Decision Tree (max_depth={d})",
                       DecisionTreeClassifier(max_depth=d, random_state=42)))

best_score = -1
best_name = None
best_pipeline = None

print("\nValidation F1-scores:")
for name, model in candidates:
    preprocessing = ColumnTransformer([
        ("numbers", StandardScaler(), numeric),
        ("categories", OneHotEncoder(handle_unknown="ignore"), categorical)
    ])
    pipeline = Pipeline([("prepare", preprocessing), ("model", model)])
    pipeline.fit(X_train, y_train)

    score = f1_score(y_val, pipeline.predict(X_val), zero_division=0)
    print(f"{name}: {score:.3f}")

    if score > best_score:
        best_score = score
        best_name = name
        best_pipeline = pipeline

print("\nChosen model:", best_name)

# Sirf best model ko test karo
predicted = best_pipeline.predict(X_test)
probability = best_pipeline.predict_proba(X_test)[:, 1]
cm = confusion_matrix(y_test, predicted)
tn, fp, fn, tp = cm.ravel()
recall = recall_score(y_test, predicted, zero_division=0)

print("\nFinal test confusion matrix:")
print(cm)
print(f"Precision: {precision_score(y_test, predicted, zero_division=0):.3f}")
print(f"Recall: {recall:.3f}")
print(f"F1-score: {f1_score(y_test, predicted, zero_division=0):.3f}")
print(f"ROC-AUC: {roc_auc_score(y_test, probability):.3f}")

print("\nConclusion:")
print(f"The model had {fn} false negatives, meaning it missed {fn} of the {fn + tp} actual subscribers.")
print(f"Its recall was {recall:.3f}, which is the share of actual subscribers it found.")
print("Reducing false negatives would increase recall and help the bank miss fewer potential customers.")