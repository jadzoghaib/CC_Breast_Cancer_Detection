"""Lambda 1: predicts M or B for one patient, stores the case, and saves the doctor's review."""
import json
import math
import os
from io import BytesIO

import boto3
import joblib

# --- CONFIGURATION ---
BUCKET_NAME = os.environ.get('MODEL_BUCKET', 'breast-cancer-prediction-models')
MODEL_KEY = 'latest_model.pkl'
DYNAMODB_TABLE = 'Patient_Entries'
SNS_TOPIC_ARN = os.environ.get('SNS_TOPIC_ARN', '')
# Optional: when set, every request must carry the same access_code.
ACCESS_CODE = os.environ.get('ACCESS_CODE', '')
N_FEATURES = 30
RESOLUTIONS = ('Confirmed', 'False Positive')

s3 = boto3.client('s3')
dynamodb = boto3.resource('dynamodb')
sns = boto3.client('sns')
table = dynamodb.Table(DYNAMODB_TABLE)

def load_model_from_s3():
    print("Loading model from S3...")
    response = s3.get_object(Bucket=BUCKET_NAME, Key=MODEL_KEY)
    model_stream = BytesIO(response['Body'].read())
    model = joblib.load(model_stream)
    print("Model loaded successfully.")
    return model

# Load model globally to reuse across invocations
model = load_model_from_s3()

def reply(status, content):
    return {'statusCode': status, 'body': json.dumps(content)}

def process_doctor_feedback(body):
    """Handles the Tick/Cross feedback from the doctor."""
    case_id = body.get('id')
    resolution = body.get('resolution')

    if not case_id or resolution not in RESOLUTIONS:
        return reply(400, f"An id and a resolution are required ({' or '.join(RESOLUTIONS)})")

    print(f"Processing feedback for Case {case_id}: {resolution}")

    # Update DynamoDB
    try:
        # 'status' is a reserved word in DynamoDB, so it needs a stand-in name (#st)
        table.update_item(
            Key={'id': case_id},
            UpdateExpression="SET doctor_resolution = :r, #st = :s",
            ConditionExpression="attribute_exists(id)",
            ExpressionAttributeNames={'#st': 'status'},
            ExpressionAttributeValues={
                ':r': resolution,
                ':s': 'Resolved'
            }
        )
        return reply(200, f"Case {case_id} resolved as {resolution}")
    except table.meta.client.exceptions.ConditionalCheckFailedException:
        return reply(404, f"Case {case_id} does not exist")
    except Exception as e:
        print(f"Error updating DynamoDB: {str(e)}")
        return reply(500, 'Database error, see the Lambda log')

def clean_features(features):
    """The 30 measurements as numbers, or None if one is missing or not a number."""
    if not isinstance(features, list) or len(features) != N_FEATURES:
        return None
    if not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in features):
        return None
    return [float(x) for x in features]

def save_case(item):
    """Store a new case. False if the id already belongs to other measurements."""
    try:
        table.put_item(Item=item, ConditionExpression='attribute_not_exists(id)')
        return True, True
    except table.meta.client.exceptions.ConditionalCheckFailedException:
        # Same patient analysed twice: keep the first record, it may be reviewed already.
        old = table.get_item(Key={'id': item['id']}).get('Item', {})
        return old.get('features') == item['features'], False

def lambda_handler(event, context):
    try:
        # Parse body
        if 'body' in event:
            if isinstance(event['body'], str):
                body = json.loads(event['body'])
            else:
                body = event['body']
        else:
            body = event

        if ACCESS_CODE and body.get('access_code') != ACCESS_CODE:
            return reply(401, 'Wrong or missing access code')

        # CHECK OPERATION TYPE
        if body.get('operation') == 'feedback':
            return process_doctor_feedback(body)

        # --- PREDICTION LOGIC ---
        features = clean_features(body.get('features'))
        case_id = str(body.get('id') or '').strip()

        if features is None or not case_id:
            return reply(400, f"An 'id' and a list of {N_FEATURES} numeric 'features' are required")

        # Predict directly from list (No Pandas needed)
        # Scikit-learn expects a 2D array: [[f1, f2, ...]]
        prediction = model.predict([features])
        result = 'M' if prediction[0] == 1 else 'B'

        print(f"Prediction for {case_id}: {result}")

        same_patient, is_new = save_case({
            'id': case_id,
            'features': str(features),
            'prediction': result,
            'status': 'Pending Review' if result == 'M' else 'Archived'
        })
        if not same_patient:
            return reply(409, f"Case id {case_id} is already used for other measurements")

        # Send SNS Alert if Malignant
        if result == 'M' and not SNS_TOPIC_ARN:
            print('WARNING: SNS_TOPIC_ARN is not set, so no alert was sent')
        elif result == 'M' and is_new:
            message = (
                f"URGENT: Malignant Case Detected\n\n"
                f"Case ID: {case_id}\n"
                f"Prediction: Malignant (M)\n"
                f"Status: Pending Doctor Review\n\n"
                f"Please log in to the dashboard to review this case immediately."
            )
            sns.publish(
                TopicArn=SNS_TOPIC_ARN,
                Message=message,
                Subject=f"Alert: Malignant Case {case_id}"
            )

        return reply(200, {'prediction': result, 'id': case_id})

    except Exception as e:
        print(f"Error: {str(e)}")
        return reply(500, 'Internal server error, see the Lambda log')
