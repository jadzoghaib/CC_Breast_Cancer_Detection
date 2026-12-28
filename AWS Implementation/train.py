"""Trains the model on the newest data in S3 and uploads it for the prediction Lambda."""
import os
import re

import boto3
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

# --- CONFIGURATION ---
DATA_PATH = 'data/clean-data.csv'  # used when S3 has no data
DATA_BUCKET = os.environ.get('DATA_BUCKET', 'breast-cancer-cleaneddata')
MODEL_FILENAME = 'latest_model.pkl'
BUCKET_NAME = os.environ.get('MODEL_BUCKET', 'breast-cancer-prediction-models')

# The 30 measurements, in the order the website sends them.
PARTS = ['radius', 'texture', 'perimeter', 'area', 'smoothness', 'compactness',
         'concavity', 'concave points', 'symmetry', 'fractal_dimension']
FEATURES = [f'{part}_{kind}' for kind in ('mean', 'se', 'worst') for part in PARTS]

def newest_data_file(s3):
    """The highest patient_data_vN.csv that the sync Lambda wrote, or the first dataset."""
    versions = [0]
    for page in s3.get_paginator('list_objects_v2').paginate(Bucket=DATA_BUCKET, Prefix='patient_data_v'):
        for obj in page.get('Contents', []):
            match = re.fullmatch(r'patient_data_v(\d+)\.csv', obj['Key'])
            if match:
                versions.append(int(match.group(1)))
    return f'patient_data_v{max(versions)}.csv' if max(versions) else 'clean-data.csv'

def load_data(s3):
    """Returns the 30 measurements and the diagnosis (1 = malignant, 0 = benign)."""
    try:
        key = newest_data_file(s3)
        df = pd.read_csv(s3.get_object(Bucket=DATA_BUCKET, Key=key)['Body'])
        print(f'Data: s3://{DATA_BUCKET}/{key}')
    except Exception as e:
        print(f'No data from S3 ({e})')
        if os.path.exists(DATA_PATH):
            print(f'Data: {DATA_PATH}')
            df = pd.read_csv(DATA_PATH)
        else:
            print("Data: scikit-learn's copy of the same dataset")
            from sklearn.datasets import load_breast_cancer
            data = load_breast_cancer()
            # scikit-learn uses 0 = malignant, the opposite of this project
            return pd.DataFrame(data.data, columns=FEATURES), pd.Series(1 - data.target)

    # Only the named measurements: the files also have an id or a row number.
    df = df[df['diagnosis'].isin(['M', 'B'])].dropna(subset=FEATURES)
    return df[FEATURES], df['diagnosis'].map({'M': 1, 'B': 0})

def train_and_upload_model():
    s3 = boto3.client('s3')
    X, y = load_data(s3)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train.to_numpy(), y_train)

    y_pred = model.predict(X_test.to_numpy())
    print('Accuracy:', accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred, target_names=['Benign', 'Malignant']))

    joblib.dump(model, MODEL_FILENAME)
    print(f'Model saved locally as {MODEL_FILENAME}')
    try:
        s3.upload_file(MODEL_FILENAME, BUCKET_NAME, MODEL_FILENAME)
        print(f'Uploaded to s3://{BUCKET_NAME}/{MODEL_FILENAME}')
    except Exception as e:
        print(f'Upload failed: {e}')
        print('Check that the AWS credentials are configured.')
    return model

if __name__ == '__main__':
    train_and_upload_model()
