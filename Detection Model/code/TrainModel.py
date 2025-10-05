# 🤖 MODEL TRAINING AND EVALUATION

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix
from xgboost import XGBClassifier
import shap
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("synthetic_drunk_data.csv")
X = df.drop("Label", axis=1)
y = df["Label"]

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# Grid search parameters
param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [4, 6],
    'learning_rate': [0.05, 0.1],
    'subsample': [0.8, 1.0],
    'colsample_bytree': [0.8, 1.0]
}

# Initialize model
model = XGBClassifier(
    eval_metric='logloss',
    random_state=42
)

# GridSearchCV
grid = GridSearchCV(
    estimator=model,
    param_grid=param_grid,
    cv=5,
    scoring='f1',
    n_jobs=-1,
    verbose=1
)

# Fit and select best model
grid.fit(X_train, y_train)
best_model = grid.best_estimator_

# Evaluate model
y_pred = best_model.predict(X_test)
print("📌 Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\n📈 Classification Report:\n", classification_report(y_test, y_pred))

# Feature importance
plt.figure(figsize=(8, 5))
sns.barplot(x=best_model.feature_importances_, y=X.columns)
plt.title("🎯 XGBoost Feature Importance")
plt.tight_layout()
plt.show()

# SHAP explainability
explainer = shap.TreeExplainer(best_model)
shap_values = explainer.shap_values(X_test)
shap.summary_plot(shap_values, X_test)

# Save model
joblib.dump(best_model, "drunk_detector_model.pkl")
print("✅ Model saved as drunk_detector_model.pkl")

# Real-time inference
sample = pd.DataFrame([{
    'A': 0.82,
    'R_time': 1.5,
    'T_std': 0.6,
    'P_count': 7,
    'Eye_AR': 0.19,
    'Yawns': 3
}])
prediction = best_model.predict(sample)[0]
prob = best_model.predict_proba(sample)[0, 1]

print(f"\n🧠 Prediction: {'🟥 Drunk' if prediction else '🟩 Sober'}")
print(f"📊 Confidence: {prob:.2f}")
