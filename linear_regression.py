# Task 3: Linear Regression on house prices

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. load the data and take a quick look
df = pd.read_csv("Housing.csv")
print(df.head())
print("Shape:", df.shape)
print("Missing values:", df.isnull().sum().sum())

# 2. preprocessing - the model only understands numbers
yes_no = ["mainroad", "guestroom", "basement", "hotwaterheating",
          "airconditioning", "prefarea"]
for col in yes_no:
    df[col] = df[col].map({"yes": 1, "no": 0})

# furnishing status has 3 values, so make dummy columns
df = pd.get_dummies(df, columns=["furnishingstatus"], drop_first=True, dtype=int)

y = df["price"]


def evaluate(name, y_test, pred):
    print(f"\n--- {name} ---")
    print(f"MAE: {mean_absolute_error(y_test, pred):,.0f}")
    print(f"MSE: {mean_squared_error(y_test, pred):,.0f}")
    print(f"R2 : {r2_score(y_test, pred):.3f}")


# 3. simple linear regression (only area)
X_train, X_test, y_train, y_test = train_test_split(
    df[["area"]], y, test_size=0.2, random_state=42)

simple = LinearRegression()
simple.fit(X_train, y_train)
pred = simple.predict(X_test)

evaluate("Simple regression (area only)", y_test, pred)
print(f"Slope: {simple.coef_[0]:,.2f}  Intercept: {simple.intercept_:,.0f}")

plt.scatter(X_test, y_test, alpha=0.6, label="actual")
plt.plot(X_test, pred, color="red", label="regression line")
plt.xlabel("Area (sq ft)")
plt.ylabel("Price")
plt.title("Area vs Price")
plt.legend()
plt.tight_layout()
plt.savefig("regression_line.png")
plt.show()

# 4. multiple linear regression (all features)
X = df.drop(columns="price")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

multi = LinearRegression()
multi.fit(X_train, y_train)
pred = multi.predict(X_test)

evaluate("Multiple regression (all features)", y_test, pred)

coefs = pd.Series(multi.coef_, index=X.columns).sort_values(ascending=False)
print("\nCoefficients:")
print(coefs.round(0))

plt.figure()
plt.scatter(y_test, pred, alpha=0.6)
plt.plot([y.min(), y.max()], [y.min(), y.max()], color="red")
plt.xlabel("Actual price")
plt.ylabel("Predicted price")
plt.title("Actual vs Predicted (multiple regression)")
plt.tight_layout()
plt.savefig("actual_vs_predicted.png")
plt.show()
