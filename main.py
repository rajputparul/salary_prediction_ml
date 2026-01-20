import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score


df = pd.read_csv("salary_data.csv")

print("First 5 rows:")
print(df.head())

print("\nDataset Info:")
print(df.info())


df.drop([
    "Job Title",
    "Salary Estimate",
    "Job Description",
    "Company Name",
    "Location",
    "Headquarters",
    "Industry",
    "Sector",
    "Revenue",
    "Competitors",
    "company_txt"
], axis=1, inplace=True)


print("\nMissing Values:")
print(df.isnull().sum())


df = pd.get_dummies(df, drop_first=True)

print("\nData after cleaning:")
print(df.head())
print("\nFinal shape:", df.shape)


plt.figure()
sns.histplot(df["avg_salary"], kde=True)
plt.title("Average Salary Distribution")
plt.xlabel("Average Salary")
plt.ylabel("Count")
plt.show()

plt.figure()
sns.scatterplot(x="age", y="avg_salary", data=df)
plt.title("Age vs Average Salary")
plt.xlabel("Age")
plt.ylabel("Average Salary")
plt.show()


plt.figure()
sns.boxplot(x="python_yn", y="avg_salary", data=df)
plt.title("Python Skill vs Salary")
plt.xlabel("Python Known (0 = No, 1 = Yes)")
plt.ylabel("Average Salary")
plt.show()


plt.figure(figsize=(10, 6))
sns.heatmap(df.corr(), cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()



# X = df.drop("avg_salary", axis=1)
# y = df["avg_salary"]

X = df.drop(["avg_salary", "min_salary", "max_salary"], axis=1)
y = df["avg_salary"]


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)


print("\nModel Performance:")
print("R2 Score:", r2_score(y_test, y_pred))


plt.figure()
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Salary")
plt.ylabel("Predicted Salary")
plt.title("Actual vs Predicted Salary")
plt.show()

print("\n Project executed successfully")
