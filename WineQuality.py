import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error

# Reproducibility
np.random.seed(42)

url = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv"
data = pd.read_csv(url, sep=';')

#  PREPARE DATA
X = data.drop(columns=['quality']).values
y = data['quality'].values

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Standardize features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Add intercept column
A_train = np.column_stack([np.ones(X_train_scaled.shape[0]), X_train_scaled])
A_test = np.column_stack([np.ones(X_test_scaled.shape[0]), X_test_scaled])

b_train = y_train
b_test = y_test

# 3. BASELINE METHOD: NORMAL EQUATIONS
ATA = A_train.T @ A_train
ATb = A_train.T @ b_train
x_normal = np.linalg.solve(ATA, ATb)

# 4. PRIMARY METHOD: QR FACTORIZATION
Q, R = np.linalg.qr(A_train)
c = Q.T @ b_train
x_qr = np.linalg.solve(R, c)

# 5. NUMERICAL STABILITY ANALYSIS
cond_ATA = np.linalg.cond(ATA)
cond_R = np.linalg.cond(R)

print(f"cond(AᵀA) = {cond_ATA:.2e}")
print(f"cond(R)   = {cond_R:.2e}")
print(f"||x_NE − x_QR|| = {np.linalg.norm(x_normal - x_qr):.2e}")

# 6. MODEL EVALUATION (QR SOLUTION)
x_final = x_qr

y_train_pred = A_train @ x_final
y_test_pred = A_test @ x_final

train_r2 = r2_score(b_train, y_train_pred)
train_rmse = np.sqrt(mean_squared_error(b_train, y_train_pred))
test_r2 = r2_score(b_test, y_test_pred)
test_rmse = np.sqrt(mean_squared_error(b_test, y_test_pred))

print(f"Train: R² = {train_r2:.4f}, RMSE = {train_rmse:.4f}")
print(f"Test:  R² = {test_r2:.4f}, RMSE = {test_rmse:.4f}")

# 7. VISUALIZATIONS
fig, axes = plt.subplots(2, 3, figsize=(15, 10))

# Actual vs Predicted
axes[0, 0].scatter(b_test, y_test_pred, alpha=0.6)
axes[0, 0].plot([b_test.min(), b_test.max()],
                [b_test.min(), b_test.max()], 'r--', lw=2)
axes[0, 0].set_xlabel("Actual Quality")
axes[0, 0].set_ylabel("Predicted Quality")
axes[0, 0].set_title(f"Actual vs Predicted (R² = {test_r2:.3f})")
axes[0, 0].grid(alpha=0.3)

# Residuals vs Predicted
residuals = b_test - y_test_pred
axes[0, 1].scatter(y_test_pred, residuals, alpha=0.6)
axes[0, 1].axhline(0, linestyle='--', lw=2)
axes[0, 1].set_xlabel("Predicted")
axes[0, 1].set_ylabel("Residuals")
axes[0, 1].set_title("Residuals vs Predicted")
axes[0, 1].grid(alpha=0.3)

# Residual Distribution
axes[0, 2].hist(residuals, bins=20, edgecolor='black', alpha=0.7)
axes[0, 2].axvline(0, linestyle='--', lw=2)
axes[0, 2].set_title("Residual Distribution")
axes[0, 2].grid(alpha=0.3)

# Coefficients
feature_names = list(data.columns[:-1])
colors = ['green' if c > 0 else 'red' for c in x_final[1:]]

axes[1, 0].barh(feature_names, x_final[1:], color=colors, edgecolor='black')
axes[1, 0].axvline(0)
axes[1, 0].set_xlabel("Standardized Coefficient Value")
axes[1, 0].set_title("OLS Coefficients (QR Solution)")
axes[1, 0].grid(alpha=0.3, axis='x')

# Residual Norm Comparison
errors = [
    np.linalg.norm(A_train @ x_normal - b_train),
    np.linalg.norm(A_train @ x_qr - b_train)
]

axes[1, 1].bar(["Normal Equations", "QR Factorization"],
               errors, edgecolor='black')
axes[1, 1].set_ylabel("‖Ax − b‖")
axes[1, 1].set_title("Residual Norm Comparison")
axes[1, 1].grid(alpha=0.3, axis='y')

# Condition Numbers
axes[1, 2].bar(["AᵀA", "R"], [cond_ATA, cond_R], edgecolor='black')
axes[1, 2].set_yscale("log")
axes[1, 2].set_ylabel("Condition Number (log scale)")
axes[1, 2].set_title("Numerical Stability")
axes[1, 2].grid(alpha=0.3, axis='y')

plt.suptitle("Wine Quality Prediction — OLS via QR Factorization",
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig("problem1_wine_quality.png", dpi=300, bbox_inches="tight")
plt.show()
