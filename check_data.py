import pandas as pd

# Load dataset
df = pd.read_csv("dataset/heart.csv")

print("First 5 rows:")
print(df.head())

print("\nShape (rows, columns):")
print(df.shape)

print("\nColumn names:")
print(df.columns)
