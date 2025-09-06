import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.feature_selection import RFE

#dataset
data = pd.read_csv("Real estate.csv")
data.columns = data.columns.str.strip()  #Clean column names
data.drop(columns=["No"], inplace=True)  #Drop index column if present

#Separate features and target
y = data["Y house price of unit area"]
X = data.drop(columns=["Y house price of unit area"])

#2. EDA: Summary and visualizations
print("Descriptive statistics:\n", data.describe())

#Histograms
data.hist(bins=20, figsize=(12, 10))
plt.tight_layout()
plt.savefig("eda_histograms.png")
plt.close()

#Correlation heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(data.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.savefig("eda_correlation.png")
plt.close()

#Scatter plots of features vs. target
for col in X.columns:
    plt.figure()
    sns.scatterplot(x=X[col], y=y)
    plt.title(f"{col} vs Price")
    plt.xlabel(col)
    plt.ylabel("Price")
    plt.tight_layout()
    plt.savefig(f"scatter_{col}.png")
    plt.close()

#3. Preprocessing
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

#Train/test split for evaluation
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

#4. Multilinear regression with RFE
best_score = float('inf')
best_n_features = 0
for n in range(1, X.shape[1] + 1):
    selector = RFE(LinearRegression(), n_features_to_select=n)
    selector = selector.fit(X_train, y_train)
    y_pred = selector.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    if mse < best_score:
        best_score = mse
        best_n_features = n

print(f"Best number of features using RFE: {best_n_features}, Test MSE: {best_score:.2f}")

# Refit final model using optimal number of features
rfe_final = RFE(LinearRegression(), n_features_to_select=best_n_features)
rfe_final.fit(X_train, y_train)
y_pred_rfe = rfe_final.predict(X_test)

#5. Lasso and Ridge
lasso = Lasso(alpha=1.0)
lasso.fit(X_train, y_train)
y_pred_lasso = lasso.predict(X_test)

ridge = Ridge(alpha=1.0)
ridge.fit(X_train, y_train)
y_pred_ridge = ridge.predict(X_test)

print("Lasso MSE:", mean_squared_error(y_test, y_pred_lasso))
print("Ridge MSE:", mean_squared_error(y_test, y_pred_ridge))

#6. SVR and Random Forest
svr = SVR(kernel='rbf', C=100)
svr.fit(X_train, y_train)
y_pred_svr = svr.predict(X_test)

rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

#7. Cross-validation for all models (MLP not used)
models = {
    "Linear Regression (RFE)": rfe_final,
    "Lasso": Lasso(alpha=1.0),
    "Ridge": Ridge(alpha=1.0),
    "SVR": make_pipeline(StandardScaler(), SVR(C=100)),
    "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42)
}

cv = KFold(n_splits=10, shuffle=True, random_state=1)
cv_results = {}
for name, model in models.items():
    scores = cross_val_score(model, X, y, cv=cv, scoring='neg_mean_squared_error')
    cv_results[name] = -scores.mean()

#Plot comparison
plt.figure(figsize=(8, 5))
plt.bar(cv_results.keys(), cv_results.values(), color='skyblue')
plt.ylabel("Cross-Validated MSE")
plt.title("Model Comparison (MSE)")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig("model_comparison.png")
plt.close()
