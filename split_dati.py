import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from pandasgui import show
import joblib
import os

# 🔹 Caricamento dati
X = pd.read_csv("Data/features.csv")
y = pd.read_csv("Data/target.csv")

# 🔹 Pulizia
X.drop(columns=["Unnamed: 0"], inplace=True, errors="ignore")
X.fillna(0, inplace=True)

# 🔹 Normalizzazione
scaler_X = StandardScaler()
X_scaled = scaler_X.fit_transform(X)

scaler_y = StandardScaler()
y_scaled = scaler_y.fit_transform(y.values.reshape(-1, 1)).ravel()

# 🔹 Split in train/val/test
X_train, X_temp, y_train, y_temp = train_test_split(X_scaled, y_scaled, test_size=0.3, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

# 🔹 Salvataggio CSV
os.makedirs("preprocessing", exist_ok=True)
pd.DataFrame(X_train).to_csv("preprocessing/X_train.csv", index=False)
pd.DataFrame(X_val).to_csv("preprocessing/X_val.csv", index=False)
pd.DataFrame(X_test).to_csv("preprocessing/X_test.csv", index=False)
pd.DataFrame(y_train).to_csv("preprocessing/y_train.csv", index=False)
pd.DataFrame(y_val).to_csv("preprocessing/y_val.csv", index=False)
pd.DataFrame(y_test).to_csv("preprocessing/y_test.csv", index=False)


# 🔹 Visualizzazione
show(pd.DataFrame(X_train))
show(pd.DataFrame(y_train))