import pandas as pd

# Load dataset
df = pd.read_csv("dataset/heart.csv")

# 1. Check missing values
print("Missing values in each column:")
print(df.isnull().sum())

# 2. Separate features and target
X = df.drop("target", axis=1)
y = df["target"]

print("\nFeatures shape:", X.shape)
print("Target shape:", y.shape)
