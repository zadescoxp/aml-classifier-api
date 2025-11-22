import pandas as pd
import joblib

def prediction(raw_transaction_data):
    # 1. Load the xgboost model
    model = joblib.load('model/aml_classifier.joblib')

    # 2. Load preprocessing artifacts
    loaded_robust_scaler = joblib.load('model/robust_scaler.joblib')
    loaded_from_bank_encoding_map = joblib.load('model/from_bank_encoding_map.joblib')
    loaded_to_bank_encoding_map = joblib.load('model/to_bank_encoding_map.joblib')
    loaded_account_encoding_map = joblib.load('model/account_encoding_map.joblib')
    loaded_account_1_encoding_map = joblib.load('model/account_1_encoding_map.joblib')
    loaded_x_train_columns = joblib.load('model/x_train_columns.joblib')

    # 3. Convert the raw input data (dictionary) to a DataFrame
    processed_df = pd.DataFrame([raw_transaction_data])

    # 4. Timestamp feature extraction
    processed_df['timestamp'] = pd.to_datetime(processed_df['timestamp'])
    processed_df['month'] = processed_df['timestamp'].dt.month
    processed_df['day'] = processed_df['timestamp'].dt.day
    processed_df['day_of_week'] = processed_df['timestamp'].dt.dayofweek
    processed_df['hour'] = processed_df['timestamp'].dt.hour
    processed_df['minute'] = processed_df['timestamp'].dt.minute
    processed_df = processed_df.drop(columns=['timestamp'])

    # 5. Categorize and one-hot encode currency
    main_currencies = ['US Dollar', 'Euro', 'Yuan', 'UK Pound']
    others_category = 'Others'
    processed_df['receiving_currency'] = processed_df['receiving_currency'].apply(lambda x: x if x in main_currencies else others_category)
    processed_df['payment_currency'] = processed_df['payment_currency'].apply(lambda x: x if x in main_currencies else others_category)
    processed_df = pd.get_dummies(processed_df, columns=['receiving_currency', 'payment_currency'])

    # 6. Categorize and one-hot encode payment format
    main_payment_formats = ['ACH', 'Cheque', 'Credit Card', 'Cash']
    others_payment_format = 'Others'
    processed_df['payment_format'] = processed_df['payment_format'].apply(lambda x: x if x in main_payment_formats else others_payment_format)
    processed_df = pd.get_dummies(processed_df, columns=['payment_format'])

    # 7. Apply frequency encoding maps (filling unseen values with 0)
    columns_to_encode = ['from_bank', 'to_bank', 'account', 'account_1']
    for col in columns_to_encode:
        if col == 'from_bank':
            processed_df[col] = processed_df[col].map(loaded_from_bank_encoding_map).fillna(0)
        elif col == 'to_bank':
            processed_df[col] = processed_df[col].map(loaded_to_bank_encoding_map).fillna(0)
        elif col == 'account':
            processed_df[col] = processed_df[col].map(loaded_account_encoding_map).fillna(0)
        elif col == 'account_1':
            processed_df[col] = processed_df[col].map(loaded_account_1_encoding_map).fillna(0)

    # 8. Scale numerical features
    columns_to_scale = ['amount_received', 'amount_paid']
    processed_df[columns_to_scale] = loaded_robust_scaler.transform(processed_df[columns_to_scale])

    # 9. Ensure preprocessed data matches the structure of x_train
    # Align columns, reindex and fill missing columns with 0
    missing_cols = set(loaded_x_train_columns) - set(processed_df.columns)
    for c in missing_cols:
        processed_df[c] = 0
    processed_df = processed_df[loaded_x_train_columns]
    
    # Ensure boolean columns are cast to int if necessary for XGBoost
    bool_cols = processed_df.select_dtypes(include='bool').columns
    for col in bool_cols:
        processed_df[col] = processed_df[col].astype(int)

    # 10. Predict using the trained xgboost model and get probabilities
    probabilities = model.predict_proba(processed_df)
    prediction = probabilities.argmax(axis=1)[0]

    if prediction == 0:
        confidence = probabilities[0, 0] # Probability of class 0 (non-laundering)
    else:
        confidence = probabilities[0, 1] # Probability of class 1 (laundering)
    
    return prediction, confidence