import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


df = pd.read_csv("titanic.csv")

print("=" * 50)
print("TITANIC DATASET ANALYSIS")
print("=" * 50)


print("\nDataset Shape:")
print(df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nMissing Values:")
print(df.isnull().sum())


df["Age"].fillna(df["Age"].median(), inplace=True)
df["Fare"].fillna(df["Fare"].median(), inplace=True)

print("\nAge Statistics:")
print(df["Age"].describe())

print("\nFare Statistics:")
print(df["Fare"].describe())


print("\nGender Distribution:")
print(df["Sex"].value_counts())


print("\nPassenger Class Distribution:")
print(df["Pclass"].value_counts())

print("\nEmbarked Distribution:")
print(df["Embarked"].value_counts())



plt.figure(figsize=(8, 5))
sns.histplot(df["Age"], bins=20, kde=True)
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Count")
plt.show()

plt.figure(figsize=(6, 4))
sns.countplot(x="Sex", data=df)
plt.title("Gender Distribution")
plt.show()


plt.figure(figsize=(6, 4))
sns.countplot(x="Pclass", data=df)
plt.title("Passenger Class Distribution")
plt.show()


plt.figure(figsize=(8, 5))
sns.histplot(df["Fare"], bins=20, kde=True)
plt.title("Fare Distribution")
plt.xlabel("Fare")
plt.ylabel("Count")
plt.show()


plt.figure(figsize=(8, 5))
sns.boxplot(x="Pclass", y="Age", data=df)
plt.title("Age vs Passenger Class")
plt.show()

plt.figure(figsize=(6, 4))
sns.countplot(x="Embarked", data=df)
plt.title("Embarkation Port Distribution")
plt.show()
avg_fare = df.groupby("Pclass")["Fare"].mean()

plt.figure(figsize=(6, 4))
avg_fare.plot(kind="bar")
plt.title("Average Fare by Passenger Class")
plt.xlabel("Passenger Class")
plt.ylabel("Average Fare")
plt.show()

print("\nAnalysis Completed Successfully!")