# Breast cancer risk prediction on AWS

Cloud Computing final project (Team 12). A doctor uploads a CSV with the 30 measurements of the Wisconsin breast cancer dataset, a model says malignant or benign, and malignant cases wait for the doctor's review. Reviewed cases go back into the training data.

**Course project, not a medical device. Never upload data of real patients.** The AWS site and API from the presentation are switched off.

## How it works

1. `AWS Implementation/train.py` trains a Random Forest on the newest data in S3 and uploads the model.
2. `AWS Implementation/index.html` reads the CSV in the browser and sends one request per patient.
3. `AWS Implementation/lambda_predictor.py` predicts, stores the case in DynamoDB and sends an alert for a malignant case. It also saves the doctor's review.
4. `AWS Implementation/lambda_sync.py` runs weekly and adds the reviewed cases to a new version of the dataset, which the next training uses.

`AWS_Implementation_Guide.ipynb` has every setup step with the same code. The notebooks in `ML Model Explanatory Notebook` show how the data was explored and the models compared.

## Files to upload

One patient per line. With a header, columns are found by name (see `data/clean-data.csv`). Without one, the last 30 columns are used in the dataset's order. A line with a missing or invalid value is refused and listed, not guessed. `data/Input Generator/csv_sample_generator.py` makes sample files.

## Before you deploy it

- Create your own key pair and keep the `.pem` file out of the repository.
- Set `ACCESS_CODE` on the predictor Lambda. Without it, anyone who knows the address can use the API.
- Use Python 3.10 for the Lambda. `sklearn_light.zip` is built for 3.10 with scikit-learn 1.7.2, and the model must be trained with that version too (`breastcancer_env.yaml`).
- Put your own API address in `PREDICT_URL` in `index.html`.

## Tests

```bash
pip install pytest "moto[s3,dynamodb,sns]" pandas scikit-learn joblib
pytest tests        # runs against a simulated AWS, no account needed
```
