import pandas as pd

df = pd.read_csv('data/superstore.csv', encoding='latin-1')

print("Shape:", df.shape)
print("\nColumns:", df.columns.tolist())
print("\nFirst 5 rows:")
print(df.head())
print("\nMissing values:")
print(df.isnull().sum())
print("\nSales by Category:")
print(df.groupby('Category')['Sales'].sum().sort_values(ascending=False))
print("\nSales by Region:")
print(df.groupby('Region')['Sales'].sum().sort_values(ascending=False))