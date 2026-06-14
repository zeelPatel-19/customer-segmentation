import pandas as pd
import numpy as np
from datetime import datetime

def load_data(clients_path='data/clients.csv', properties_path='data/properties.csv'):
    clients = pd.read_csv(clients_path)
    properties = pd.read_csv(properties_path)
    return clients, properties

def clean_clients(df):
    # Convert date_of_birth to datetime and compute age (as of 2025)
    df['date_of_birth'] = pd.to_datetime(df['date_of_birth'], errors='coerce')
    current_year = 2025
    df['age'] = current_year - df['date_of_birth'].dt.year
    df['age'] = df['age'].clip(18, 100)  # reasonable bounds
    # Drop rows with missing essential fields
    df = df.dropna(subset=['client_id', 'age', 'satisfaction_score', 'loan_applied'])
    return df

def clean_properties(df):
    # Remove $ and commas from sale_price, convert to float
    df['sale_price'] = df['sale_price'].replace('[\$,]', '', regex=True).astype(float)
    # Convert transaction_date to datetime
    df['transaction_date'] = pd.to_datetime(df['transaction_date'], format='%d-%m-%Y', errors='coerce')
    # Keep only 'Sold' listings (ignore available)
    df = df[df['listing_status'] == 'Sold'].copy()
    return df

def merge_clients_properties(clients, properties):
    # Aggregate properties per client
    agg = properties.groupby('client_ref').agg(
        total_spent=('sale_price', 'sum'),
        avg_price=('sale_price', 'mean'),
        num_properties=('sale_price', 'count'),
        avg_floor_area=('floor_area_sqft', 'mean'),
        first_purchase=('transaction_date', 'min')
    ).reset_index()
    agg.rename(columns={'client_ref': 'client_id'}, inplace=True)
    
    # Merge with clients
    merged = clients.merge(agg, on='client_id', how='inner')
    return merged