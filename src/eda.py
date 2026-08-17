import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing


# Load dataset
housing = fetch_california_housing(as_frame=True)
df = housing.frame


# Basic inspection
print("\nFirst 5 rows:")
print(df.head())

print("\nShape:")
print(df.shape)

print("\nColumns:")
print(df.columns)

print("\nMissing values:")
print(df.isna().sum())

print("\nDuplicate rows:")
print(df.duplicated().sum())

print("\nStatistics:")
print(df.describe())


# Correlation with target
correlation = df.corr()["MedHouseVal"].sort_values(ascending=False)

print("\nCorrelation with house value:")
print(correlation)


# Target distribution
plt.hist(df["MedHouseVal"], bins=30)

plt.xlabel("Median House Value")
plt.ylabel("Number of Houses")
plt.title("Distribution of House Values")

plt.show()


# Income vs house value
plt.scatter(
    df["MedInc"],
    df["MedHouseVal"],
    alpha=0.2
)

plt.xlabel("Median Income")
plt.ylabel("Median House Value")
plt.title("Median Income vs House Value")

plt.show()