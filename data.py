import pandas as pd
from pandasgui import show

df=pd.read_csv("Data/final_dataset.csv")
df.rename(columns={"price": "target"}, inplace=True)
df_features = df.drop(columns=['target'])
print(df_features.shape)
# Separa solo la colonna 'target'
df_target = df[['target']]

# Salva i due file
df_features.to_csv("Data/features.csv", index=False)
df_target.to_csv("Data/target.csv", index=False)
show(df_features)