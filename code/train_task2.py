import numpy as np
import pandas as pd
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.metrics import roc_auc_score, classification_report
import random, numpy as np, torch
from submission_helper import save_task2_model


random.seed(42); np.random.seed(42); torch.manual_seed(42)


df = pd.read_csv("../datasets/task2_train.csv")
X_all = df.drop(columns=["y"]).values
y_all = df["y"].values

df_test = pd.read_csv("../datasets/task2_test_public.csv")
X_test = df_test.values

X_train, X_val, y_train, y_val = train_test_split(X_all, y_all, test_size=0.2, random_state=42, stratify=y_all)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

param_grid = {
    'alpha': [0.0001, 0.001, 0.01, 0.1],
    'eta0': [0.01, 0.05, 0.1],
    'class_weight': [None, 'balanced']
}

sgd = SGDClassifier(
    loss='log_loss',
    penalty='l1',
    random_state=42,
    max_iter=1000,
    tol=1e-3,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=10
)

grid = GridSearchCV(
    sgd, param_grid, cv=3, scoring='roc_auc', n_jobs=-1, verbose=1
)
grid.fit(X_train_scaled, y_train)

print("Лучшие параметры:", grid.best_params_)
print("Лучший AUC на кросс-валидации:", grid.best_score_)

best_model = grid.best_estimator_
y_val_pred = best_model.predict_proba(X_val_scaled)[:, 1]
val_auc = roc_auc_score(y_val, y_val_pred)
print(f"AUC на валидации: {val_auc:.4f}")

coef = best_model.coef_.flatten()
zero_coef = np.sum(np.abs(coef) < 1e-10)
print(f"Обнулено признаков: {zero_coef} из {len(coef)} ({100*zero_coef/len(coef):.1f}%)")

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

final_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('clf', SGDClassifier(loss='log_loss', penalty='l1',
                          alpha=grid.best_params_['alpha'],
                          eta0=grid.best_params_.get('eta0', 0.01),
                          class_weight=grid.best_params_.get('class_weight', None),
                          random_state=42, max_iter=1000, tol=1e-3,
                          early_stopping=True, validation_fraction=0.1, n_iter_no_change=10))
])
final_pipeline.fit(X_all, y_all)

save_task2_model(final_pipeline, "../task2_model.pkl")
