import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder

def create_additional_features(df):
    # Log transform total_spent to reduce skew
    df['log_total_spent'] = np.log1p(df['total_spent'])
    
    # International buyer flag (if country != 'USA')
    df['is_international'] = (df['country'] != 'USA').astype(int)
    
    # Binary encoding for acquisition_purpose (Investment=1, Home=0)
    df['purpose_investment'] = (df['acquisition_purpose'] == 'Investment').astype(int)
    
    # Binary encoding for loan_applied (Yes=1, No=0)
    df['loan_binary'] = (df['loan_applied'] == 'Yes').astype(int)
    
    # Binary encoding for client_type (Company=1, Individual=0)
    df['is_company'] = (df['client_type'] == 'Company').astype(int)
    
    return df

def select_features_for_clustering(df):
    # Features to be used in clustering
    feature_cols = [
        'log_total_spent',
        'avg_price',
        'num_properties',
        'age',
        'satisfaction_score',
        'loan_binary',
        'purpose_investment',
        'is_company',
        'is_international'
    ]
    # Drop rows with missing values in these columns
    X = df[feature_cols].dropna()
    # Keep client_id for later mapping
    valid_ids = df.loc[X.index, 'client_id']
    return X, valid_ids, feature_cols

def scale_features(X):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, scaler