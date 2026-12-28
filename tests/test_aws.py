"""The three AWS scripts against a simulated AWS (moto). No account or network needed."""
import importlib.util
import json
from pathlib import Path

import boto3
import pandas as pd
import pytest
from moto import mock_aws

ROOT = Path(__file__).parent.parent
AWS = ROOT / "AWS Implementation"


def load(name):
    spec = importlib.util.spec_from_file_location(name, AWS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def aws(monkeypatch, tmp_path):
    for k in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"):
        monkeypatch.setenv(k, "testing")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "eu-central-1")
    monkeypatch.chdir(tmp_path)   # the model file is written here
    with mock_aws():
        s3 = boto3.client("s3")
        for bucket in ("breast-cancer-prediction-models", "breast-cancer-cleaneddata"):
            s3.create_bucket(Bucket=bucket, CreateBucketConfiguration={"LocationConstraint": "eu-central-1"})
        s3.upload_file(str(ROOT / "data/clean-data.csv"), "breast-cancer-cleaneddata", "clean-data.csv")
        boto3.client("dynamodb").create_table(
            TableName="Patient_Entries", BillingMode="PAY_PER_REQUEST",
            KeySchema=[{"AttributeName": "id", "KeyType": "HASH"}],
            AttributeDefinitions=[{"AttributeName": "id", "AttributeType": "S"}])
        monkeypatch.setenv("SNS_TOPIC_ARN", boto3.client("sns").create_topic(Name="alerts")["TopicArn"])
        yield s3


def ask(predictor, **body):
    r = predictor.lambda_handler({"body": json.dumps(body)}, None)
    return r["statusCode"], json.loads(r["body"])


def patients():
    train = load("train")
    df = pd.read_csv(ROOT / "data/clean-data.csv")
    return [(row["diagnosis"], [float(row[f]) for f in train.FEATURES]) for _, row in df.iterrows()]


def test_whole_loop(aws):
    load("train").train_and_upload_model()
    predictor = load("lambda_predictor")
    data = patients()
    hits = sum(int(m == {"M": 1, "B": 0}[d]) for m, (d, _) in zip(predictor.model.predict([f for _, f in data]), data))
    assert hits / len(data) > 0.97

    sick = next(f for d, f in data if d == "M")
    well = next(f for d, f in data if d == "B")
    assert ask(predictor, id="p1", features=sick) == (200, {"prediction": "M", "id": "p1"})
    assert ask(predictor, id="p2", features=well) == (200, {"prediction": "B", "id": "p2"})
    assert ask(predictor, id="p1", features=sick)[0] == 200    # same patient again
    assert ask(predictor, id="p1", features=well)[0] == 409    # another patient, same id
    assert ask(predictor, id="p3", features=sick[:-1])[0] == 400
    assert ask(predictor, id="p3", features=sick[:-1] + [None])[0] == 400

    assert ask(predictor, operation="feedback", id="p1", resolution="Confirmed")[0] == 200
    assert ask(predictor, operation="feedback", id="nobody", resolution="Confirmed")[0] == 404
    case = predictor.table.get_item(Key={"id": "p1"})["Item"]
    assert (case["status"], case["doctor_resolution"]) == ("Resolved", "Confirmed")

    sync = load("lambda_sync")
    assert "Appended 1 cases" in sync.lambda_handler({}, None)["body"]
    assert "No new" in sync.lambda_handler({}, None)["body"]
    train = load("train")
    assert train.newest_data_file(aws) == "patient_data_v1.csv"
    X, y = train.load_data(aws)
    assert len(X) == len(data) + 1 and list(X.iloc[-1]) == sick and y.iloc[-1] == 1


def test_sync_stops_when_the_data_cannot_be_read(aws):
    aws.put_object(Bucket="breast-cancer-cleaneddata", Key="patient_data_v3.csv", Body=b"id,diagnosis\n")
    sync = load("lambda_sync")
    assert sync.get_latest_dataset()[1] == 4
    aws.delete_object(Bucket="breast-cancer-cleaneddata", Key="patient_data_v3.csv")
    aws.delete_object(Bucket="breast-cancer-cleaneddata", Key="clean-data.csv")
    with pytest.raises(Exception):
        sync.get_latest_dataset()


def test_without_s3_data_malignant_is_still_one(aws):
    aws.delete_object(Bucket="breast-cancer-cleaneddata", Key="clean-data.csv")
    X, y = load("train").load_data(aws)      # scikit-learn's copy
    assert X.shape == (569, 30) and y.sum() == 212   # 212 malignant patients


def test_access_code(aws, monkeypatch):
    load("train").train_and_upload_model()
    monkeypatch.setenv("ACCESS_CODE", "open")
    predictor = load("lambda_predictor")
    sick = patients()[0][1]
    assert ask(predictor, id="p1", features=sick)[0] == 401
    assert ask(predictor, id="p1", features=sick, access_code="open")[0] == 200


def test_guide_has_the_same_code():
    cells = json.loads((ROOT / "AWS_Implementation_Guide.ipynb").read_text(encoding="utf-8"))["cells"]
    for index, name in {3: "train.py", 5: "lambda_predictor.py", 7: "index.html", 9: "lambda_sync.py"}.items():
        assert "".join(cells[index]["source"]).strip() == (AWS / name).read_text(encoding="utf-8").strip(), name
