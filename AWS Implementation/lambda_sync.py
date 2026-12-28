"""Lambda 2: adds reviewed cases to the training data in S3 (weekly)."""
import json
import boto3
import csv
import io
import os
from boto3.dynamodb.conditions import Attr

# --- CONFIGURATION ---
DYNAMODB_TABLE = 'Patient_Entries'
S3_BUCKET = os.environ.get('DATA_BUCKET', 'breast-cancer-cleaneddata')
BASE_DATA_FILE = 'clean-data.csv'

# HEADERS: ID first, then Diagnosis, then Features
CSV_HEADERS = [
    'id', 'diagnosis',
    'radius_mean', 'texture_mean', 'perimeter_mean', 'area_mean', 'smoothness_mean',
    'compactness_mean', 'concavity_mean', 'concave points_mean', 'symmetry_mean', 'fractal_dimension_mean',
    'radius_se', 'texture_se', 'perimeter_se', 'area_se', 'smoothness_se',
    'compactness_se', 'concavity_se', 'concave points_se', 'symmetry_se', 'fractal_dimension_se',
    'radius_worst', 'texture_worst', 'perimeter_worst', 'area_worst', 'smoothness_worst',
    'compactness_worst', 'concavity_worst', 'concave points_worst', 'symmetry_worst', 'fractal_dimension_worst'
]

s3 = boto3.client('s3')
dynamodb = boto3.resource('dynamodb')
table = dynamodb.Table(DYNAMODB_TABLE)

def get_latest_dataset():
    """
    Returns (content of the newest dataset, next version number).

    An error stops the sync. Going on without the newest file would write a
    smaller file over an existing version.
    """
    latest_version = 0
    for page in s3.get_paginator('list_objects_v2').paginate(Bucket=S3_BUCKET, Prefix='patient_data_v'):
        for obj in page.get('Contents', []):
            number = obj['Key'][len('patient_data_v'):-len('.csv')]
            if obj['Key'].endswith('.csv') and number.isdigit():
                latest_version = max(latest_version, int(number))

    latest_file = f'patient_data_v{latest_version}.csv' if latest_version else BASE_DATA_FILE
    print(f"Latest dataset found: {latest_file}")
    content = s3.get_object(Bucket=S3_BUCKET, Key=latest_file)['Body'].read().decode('utf-8')
    return content, latest_version + 1

def determine_diagnosis(prediction, resolution):
    """
    Determines the true diagnosis (M/B) based on prediction and doctor feedback.
    """
    pred_str = str(prediction).lower()
    res_str = str(resolution).lower()
    
    # Check for 'm' (from your screenshot) or 'malignant'
    is_predicted_malignant = ('m' == pred_str) or ('malignant' in pred_str)
    
    if 'confirmed' in res_str:
        return 'M' if is_predicted_malignant else 'B'
        
    elif 'false positive' in res_str:
        # Doctor disagrees.
        # If predicted Malignant but marked False Positive -> It is Benign.
        if is_predicted_malignant:
            return 'B'
        # If predicted Benign but marked False Positive (False Negative) -> It is Malignant.
        else:
            return 'M'
            
    return 'M' if is_predicted_malignant else 'B'

def lambda_handler(event, context):
    print("Starting Sync Process...")
    
    # 1. Scan DynamoDB for new resolved cases
    try:
        response = table.scan(
            FilterExpression=(
                (Attr('doctor_resolution').eq('Confirmed') | Attr('doctor_resolution').eq('False Positive')) & 
                Attr('is_exported').ne('True')
            )
        )
        items = response.get('Items', [])
        
        while 'LastEvaluatedKey' in response:
            response = table.scan(
                FilterExpression=(
                    (Attr('doctor_resolution').eq('Confirmed') | Attr('doctor_resolution').eq('False Positive')) & 
                    Attr('is_exported').ne('True')
                ),
                ExclusiveStartKey=response['LastEvaluatedKey']
            )
            items.extend(response.get('Items', []))
            
        print(f"Found {len(items)} new resolved cases to export.")
        
        if not items:
            return {
                'statusCode': 200,
                'body': json.dumps('No new resolved cases to export.')
            }

        # 2. Get Latest Dataset Content (Cumulative)
        current_csv_content, next_version = get_latest_dataset()
        
        # 3. Append New Data
        # We use StringIO to append to the existing string
        csv_buffer = io.StringIO()
        csv_buffer.write(current_csv_content)
        
        # Ensure we are on a new line if the previous file didn't end with one
        if not current_csv_content.endswith('\n'):
            csv_buffer.write('\n')
            
        writer = csv.DictWriter(csv_buffer, fieldnames=CSV_HEADERS)
        # Do NOT write header, as it's already in the existing content
        
        items_to_update = []
        
        for item in items:
            row = {}
            
            # 1. ID
            row['id'] = item.get('id', 'unknown')
            
            # 2. Diagnosis
            pred = item.get('prediction', '')
            res = item.get('doctor_resolution', '')
            row['diagnosis'] = determine_diagnosis(pred, res)
            
            # 3. Features (Unpacking the list from DynamoDB)
            features_data = item.get('features', [])
            
            # Stored as text, e.g. "[1.0, 2.0]"
            try:
                features_list = json.loads(features_data) if isinstance(features_data, str) else list(features_data)
                values = [float(x) for x in features_list]
            except (TypeError, ValueError):
                values = []
            if len(values) != len(CSV_HEADERS) - 2:
                # Filling gaps with zeros would teach the model wrong values.
                print(f"Skipped {row['id']}: {len(values)} measurements instead of {len(CSV_HEADERS) - 2}")
                continue
            row.update(zip(CSV_HEADERS[2:], values))

            writer.writerow(row)
            items_to_update.append(item['id'])

        if not items_to_update:
            return {'statusCode': 200, 'body': json.dumps('No complete cases to export.')}

        # 4. Upload New Cumulative Version
        new_filename = f'patient_data_v{next_version}.csv'
        print(f"Uploading cumulative data to {new_filename}...")
        
        s3.put_object(
            Bucket=S3_BUCKET,
            Key=new_filename,
            Body=csv_buffer.getvalue()
        )
        
        # 5. Mark items as exported
        print(f"Marking {len(items_to_update)} items as exported...")
        for item_id in items_to_update:
            table.update_item(
                Key={'id': item_id},
                UpdateExpression="set is_exported = :val",
                ExpressionAttributeValues={':val': 'True'}
            )
            
        return {
            'statusCode': 200,
            'body': json.dumps(f"Success! Appended {len(items_to_update)} cases to {new_filename}")
        }

    except Exception as e:
        print(f"Error: {str(e)}")
        return {
            'statusCode': 500,
            'body': json.dumps(f"Error syncing data: {str(e)}")
        }
