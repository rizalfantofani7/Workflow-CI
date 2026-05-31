import os
import pandas as pd
import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, classification_report
)
import matplotlib.pyplot as plt
import seaborn as sns
import mlflow
import mlflow.sklearn
import tempfile
import argparse

FITUR = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']
TARGET = 'Survived'
NAMA_KELAS = ['Tidak Selamat', 'Selamat']


def muat_data(train_path, test_path):
    df_train = pd.read_csv(train_path)
    df_test = pd.read_csv(test_path)
    X_train = df_train[FITUR]
    y_train = df_train[TARGET]
    X_test = df_test[FITUR]
    y_test = df_test[TARGET]
    return X_train, X_test, y_train, y_test


def buat_confusion_matrix_plot(y_test, y_pred):
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=NAMA_KELAS, yticklabels=NAMA_KELAS, ax=ax
    )
    ax.set_xlabel('Prediksi')
    ax.set_ylabel('Aktual')
    ax.set_title('Confusion Matrix - SVM Titanic')
    plt.tight_layout()
    tmp = tempfile.NamedTemporaryFile(suffix='.png', delete=False)
    fig.savefig(tmp.name, dpi=120, bbox_inches='tight')
    plt.close(fig)
    return tmp.name


def latih_dan_log(X_train, X_test, y_train, y_test, C, kernel, gamma):
    # Saat dijalankan via mlflow run, run sudah aktif otomatis
    param_grid = {
        'C': [float(C)],
        'kernel': [kernel],
        'gamma': [gamma]
    }

    grid = GridSearchCV(
        SVC(random_state=42, probability=True),
        param_grid, cv=5, scoring='accuracy', n_jobs=-1
    )
    grid.fit(X_train, y_train)
    model = grid.best_estimator_

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)

    mlflow.log_param("kernel", grid.best_params_['kernel'])
    mlflow.log_param("C", grid.best_params_['C'])
    mlflow.log_param("gamma", grid.best_params_['gamma'])

    mlflow.log_metric("accuracy", acc)
    mlflow.log_metric("precision", precision)
    mlflow.log_metric("recall", recall)
    mlflow.log_metric("f1_score", f1)
    mlflow.log_metric("roc_auc", auc)
    mlflow.log_metric("cv_accuracy", grid.best_score_)

    path_cm = buat_confusion_matrix_plot(y_test, y_pred)
    mlflow.log_artifact(path_cm, artifact_path="plots")

    mlflow.sklearn.log_model(model, artifact_path="model")

    print(f"Accuracy: {acc:.4f} | F1: {f1:.4f} | AUC: {auc:.4f}")
    print(classification_report(y_test, y_pred, target_names=NAMA_KELAS))

    return model


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_path', default='titanic_preprocessing_train.csv')
    parser.add_argument('--test_path', default='titanic_preprocessing_test.csv')
    parser.add_argument('--C', default=1.0, type=float)
    parser.add_argument('--kernel', default='rbf')
    parser.add_argument('--gamma', default='scale')
    args = parser.parse_args()

    X_train, X_test, y_train, y_test = muat_data(args.train_path, args.test_path)
    latih_dan_log(X_train, X_test, y_train, y_test, args.C, args.kernel, args.gamma)
