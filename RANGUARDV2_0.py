#RANGUARD version 2.0 - working

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, RepeatVector, TimeDistributed, Dense
from tensorflow.keras.callbacks import EarlyStopping
import logging
import os, json, joblib
from pathlib import Path



#Logging section
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("pipline.log"),
        logging.StreamHandler()
    ]

)
logger = logging.getLogger(__name__)



TIME_STEPS = 24
RECON_ERROR_THRESHOLD = 0.96  # 96th percentile

# Sliding window sequences for LSTM training
def create_sequences(data, time_steps=TIME_STEPS):
    logger.info("Creating sequences")
    """
    Convert a 1D array into overlapping sequences for LSTM input.
    
    Args:
        data: Normalized feature data as numpy array.
        time_steps: Length of each sequence.
    
    Returns:
        3D numpy array shaped (num_sequences, time_steps, 1).
    """
    
    sequences = []
    for i in range(len(data) - time_steps):
        sequences.append(data[i:i + time_steps])
    logger.info("Sequences complete")
    return np.array(sequences)

# Def builds univariate LSTM Autoencoder model
def build_model(input_shape):
    logger.info("Building model")
    """
    Builds LSTM Autoencoder model.
    
    Args:
        input_shape:
    
    Returns:
        LSTM-AE model
    """
    
    inputs = Input(shape=input_shape)
    x = LSTM(128, activation='relu', return_sequences=True)(inputs)
    x = LSTM(64, activation='relu', return_sequences=False)(x)
    x = RepeatVector(input_shape[0])(x)
    x = LSTM(64, activation='relu', return_sequences=True)(x)
    x = LSTM(128, activation='relu', return_sequences=True)(x)
    outputs = TimeDistributed(Dense(input_shape[1]))(x)
    model = Model(inputs, outputs)
    model.compile(optimizer='adam', loss='mse')
    logger.info("Model built")
    return model

def anomaly_totals(anomaly_df):
    logger.info("Sorting anomaly dataset")
    
    # List of anomaly indicator columns (exclude non-feature columns)
    feature_cols = anomaly_df.columns.difference(["Cluster", "SITEID"])

    # Sum anomalies across all features per row
    anomaly_df["Total_Anomalies"] = anomaly_df[feature_cols].sum(axis=1)
    
    return anomaly_df

#Def takes anomaly df as input, exports new df with site classifications
def classify_row(anomaly_df):
    logger.info("Classifying dataset")
    
    """
    Takes output anomaly dataframe and classifies each row
    
    Args:
        anomaly_df: The processed LSTM-AE anomaly dataframe
    
    Returns:
        anomaly_df with an additional "Class" column following classification logic 
    """
    
    total = anomaly_df['Total_Anomalies']
    
    # Extract anomaly counts per feature
    feature_cols = [
        'DL_VOL_TX_NSA_TOTAL_bytes',
        'AVE_NUMBER_OF_NSA_USERS',
        'AVE_NSA_USER_HOLDING_TIME',
        'DL_DELAY_TOTAL_ms',
        'RACH_FAIL',
        'POWER_CONSUMED_KWH',
        'PRB_UTIL'
    ]
    
    feature_anomalies = anomaly_df[feature_cols].values
    dominant_feature = feature_anomalies.max()
    dominant_ratio = dominant_feature / total if total > 0 else 0
    features_10plus = sum(x >= 10 for x in feature_anomalies)
    features_5plus = sum(x >= 5 for x in feature_anomalies)
    
    if total >= 100:
        if dominant_ratio >= 0.7:
            return 1  # High Dominant
        elif features_10plus >= 3:
            return 2  # High Mixed
    elif 50 <= total < 100:
        if dominant_ratio >= 0.7:
            return 3  # Moderate Dominant
        elif features_5plus >= 2:
            return 4  # Moderate Mixed
    elif 10 <= total < 50:
        return 5  # Low-Level
    else:
        return 6  # Normal

def LSTM_Training(df, TIME_STEPS=24, RECON_ERROR_THRESHOLD=0.96, create_sequences=None, build_model=None):
    
    logger.info("Training LSTM-AE")
    
    """
    Trains LSTM-AE
    
    Args:
        df:
        TIME_STEPS: timesteps for model sequence training, set to 24 for single day seasonality
        RECON_ERROR_THRESHOLD: defines the threshold for anomaly detection max of 1, set to 0.96.
        create_sequences: imports sequences for model training
        build_model: imports LSTM-AE model parameters
    
    Returns:
        Anomaly detection dataframe with anomaly score totals
    """
    
    
    # Initialize dictionary to collect anomaly counts
    anomaly_counts = {}
    # Process each cluster
    for cluster_id in df['Cluster'].unique():
        print(f"\nProcessing Cluster {cluster_id}...")
        anomaly_counts[cluster_id] = {}

        cluster_df = df[df['Cluster'] == cluster_id].copy()
        cluster_df.sort_values(by=["SITEID", "DATETIMESTAMP"], inplace=True)

        site_ids_full = cluster_df["SITEID"].values
        timestamps = cluster_df["DATETIMESTAMP"].iloc[TIME_STEPS:].reset_index(drop=True)

        # Drop non-feature columns
        features = cluster_df.drop(columns=["DATETIMESTAMP", "SITEID", "Cluster"])
        feature_names = features.columns.tolist()
        
        all_loss_histories = {} 

        for feat in feature_names:
            logger.info(f"Training on feature: {feat}")
            print(f"Training on feature: {feat}")
            feat_data = features[[feat]].values

            # Normalize performance features
            scaler = StandardScaler()
            feat_scaled = scaler.fit_transform(feat_data)

            # aquire sliding window sequences
            X_seq = create_sequences(feat_scaled)
            X_seq = X_seq.reshape(X_seq.shape[0], X_seq.shape[1], 1)

            # Train/test split
            X_train, X_test = train_test_split(X_seq, test_size=0.2, random_state=42)

            # Build and train model
            model = build_model(X_train.shape[1:])
            es = EarlyStopping(patience=5, restore_best_weights=True)
            history = model.fit(X_train, X_train, epochs=10, batch_size=32,
                    validation_split=0.1, callbacks=[es], verbose=0)
                # Store loss values
            all_loss_histories[feat] = {
                'loss': history.history['loss'],
                'val_loss': history.history['val_loss']}
        
            
            # Predict reconstruction and compute MSE
            X_pred = model.predict(X_seq)
            mse = np.mean(np.mean(np.square(X_seq - X_pred), axis=2), axis=1)

            # Threshold and anomalies
            threshold = np.percentile(mse, RECON_ERROR_THRESHOLD * 100)
            anomalies = mse > threshold

            # Align site IDs
            site_ids = site_ids_full[TIME_STEPS:]
            site_ids = site_ids[:len(mse)]
            timestamps = timestamps[:len(mse)]

            # Count anomalies per SITEID
            for site, is_anomaly in zip(site_ids, anomalies):
                if site not in anomaly_counts[cluster_id]:
                    anomaly_counts[cluster_id][site] = {}
                if feat not in anomaly_counts[cluster_id][site]:
                    anomaly_counts[cluster_id][site][feat] = 0
                if is_anomaly:
                    anomaly_counts[cluster_id][site][feat] += 1
            logger.info(f"Anomalies detected for feature {feat}: {np.sum(anomalies)}")
                # --- Plot each feature with anomaly markers ---
                
            # Prepare results dataframe
            results_df = pd.DataFrame({
               "DATETIMESTAMP": timestamps,
               "SITEID": site_ids,
               "RECON_ERROR": mse,
               "IS_ANOMALY": anomalies.astype(int)
            })
            logger.info("would be plotting data")
        ### Plots:
        # Add features back (aligned)
            X_plot = feat_scaled[TIME_STEPS:]
            results_df[feat] = X_plot[:, 0]

            plt.figure(figsize=(12, 6))
            for site_id in results_df["SITEID"].unique():
               site_data = results_df[results_df["SITEID"] == site_id]
               plt.plot(site_data["DATETIMESTAMP"], site_data[feat],
                       label=f"Site {site_id}", alpha=0.6)
               anomaly_points = site_data[site_data["IS_ANOMALY"] == 1]
               if not anomaly_points.empty:
                   plt.scatter(anomaly_points["DATETIMESTAMP"], anomaly_points[feat],
                               color='red', marker='o', s=40,
                               label=f"Anomaly Site {site_id}")
            plt.title(f"Cluster {cluster_id} - Feature: {feat} - Anomalies by Site", fontsize = 18)
            plt.xlabel("Time",fontsize = 15)
            plt.ylabel(f"Normalized {feat}",fontsize = 15)
            plt.legend(loc='upper right', bbox_to_anchor=(1.15, 1))
            plt.tight_layout()
            plt.savefig(f"Anomaly_plot_{feat}_cluster{cluster_id}.png")
            plt.show()
            
        #Plot training loss for each feature per cluster
        plt.figure(figsize=(10, 6))
        for feat, losses in all_loss_histories.items():
           plt.plot(losses['loss'], label=f'{feat} - Train', linestyle='-')
           plt.plot(losses['val_loss'], label=f'{feat} - Val', linestyle='--')

        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title(f'LSTM Training and Validation Loss by Feature (cluster = {cluster_id})')
        plt.legend()
        plt.ylim(0, 1)
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(f"Training_Val_Loss{cluster_id}.png")
        plt.show()

    # Converts dictionary to DataFrame for anomaly analysis
    output_rows = []
    logger.info("Outputting results")
    for cluster_id, site_dict in anomaly_counts.items():
        for site_id, feat_dict in site_dict.items():
            row = {'Cluster': cluster_id, 'SITEID': site_id}
            row.update(feat_dict)
            output_rows.append(row)
    logger.info("Anomaly Detection Complete")
    return output_rows


#Save outputs as df
base_dir = Path(__file__).parent
data_folder = base_dir/"data"
output_folder = base_dir/"Classifications"
output_folder.mkdir(exist_ok=True)

for file_path in data_folder.glob("*.csv"):
    
    try:
        logger.info(f"Processing file: {file_path.name}")
        df = pd.read_csv(file_path, encoding='utf-8')
        print(f"file loaded:{file_path.name}")

        
        # if df.empty:
        #     logger.warning(f"File empty: {file_path.name}")
        #     continue

        #Classify and save 
        print("Training....")
        anomaly_scores=LSTM_Training(df, TIME_STEPS=TIME_STEPS, RECON_ERROR_THRESHOLD=RECON_ERROR_THRESHOLD, create_sequences=create_sequences, build_model=build_model)
        print("Training complete")
        anomaly_df = pd.DataFrame(anomaly_scores)
        print("To df complete")
        anomaly_df = anomaly_totals(anomaly_df)
        print("Anomaly totals complete")
        anomaly_df["Class_Label"] = anomaly_df.apply(classify_row, axis=1)
        print("Classification complete")
        anomaly_df = anomaly_df.sort_values(by = "Total_Anomalies", ascending=False)
        print("Sort df complete")
        print(anomaly_df.head(5))
        print("explorting to csv...")
        anomaly_df.to_csv("class_csv.csv", index=False)
        logger.info(f"Finished classifying: {file_path.name}")
        
    except Exception as e:
        logger.error(f"Error processing {file_path.name}:{e}")
    
logger.info("--------------- Ranguard Run Complete ---------------")
    

