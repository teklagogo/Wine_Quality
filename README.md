#  Wine Quality Prediction using OLS via QR Factorization

> **NLA with ML | CP#2** — Kutaisi International University  
> *Tekla Mamageishvili*

---

## Overview

This project applies **Ordinary Least Squares (OLS)** regression to predict red wine quality from physicochemical properties. Two solution methods are compared:

- **Normal Equations** (baseline) — simple but numerically unstable
- **QR Factorization** (primary) — numerically stable and preferred in practice

The focus is not just on predictive performance, but on the **numerical stability** of each approach, analyzed via condition numbers.

---

## Dataset

| Property          | Value                                      |
|-------------------|--------------------------------------------|
| Source            | [UCI Wine Quality Dataset](https://archive.ics.uci.edu/ml/datasets/Wine+Quality) |
| Wine type         | Red                                        |
| Samples           | 1599                                       |
| Features          | 11                                         |
| Target variable   | Quality score (integer-valued)             |

**Input features:** fixed acidity, volatile acidity, citric acid, residual sugar, chlorides, free sulfur dioxide, total sulfur dioxide, density, pH, sulphates, alcohol

> All features are standardized to zero mean and unit variance. An intercept term is added separately and is not standardized.

---

## Mathematical Formulation

Let **A ∈ ℝᵐˣⁿ** be the design matrix (with intercept) and **b ∈ ℝᵐ** the target vector.

**OLS problem:**
```
min ‖Ax − b‖²
 x
```

---

## Solution Methods

### 1. Normal Equations (Baseline)

```
AᵀAx = Aᵀb   →   x = (AᵀA)⁻¹Aᵀb
```

> ⚠️ Forming **AᵀA** squares the condition number of **A**, making this approach numerically unstable. Used only as a baseline.

### 2. QR Factorization (Primary)

```
A = QR   →   Rx = Qᵀb
```

where **Q** has orthonormal columns and **R** is upper triangular. Avoids forming **AᵀA** entirely.

**Numerical equivalence confirmed:** `‖x_NE − x_QR‖ = 1.88 × 10⁻¹⁵`

---

## Numerical Stability Analysis

| Matrix    | Condition Number κ     |
|-----------|------------------------|
| AᵀA       | 4.93 × 10¹             |
| R (QR)    | 7.02                   |

QR factorization improves numerical conditioning by a factor of ~7 compared to the Normal Equations approach.

---

## Experimental Setup

| Parameter        | Value                                    |
|------------------|------------------------------------------|
| Train/test split | 80% / 20%                                |
| Random seed      | 42                                       |
| Metrics          | R², RMSE                                 |
| Implementation   | Python (NumPy, Pandas, Scikit-learn, Matplotlib) |

---

## Results

| Method                       | R² (Test) | RMSE (Test) |
|------------------------------|-----------|-------------|
| Normal Equations (Baseline)  | 0.4032    | 0.6245      |
| QR Factorization (Primary)   | 0.4032    | 0.6245      |

Both methods produce **identical predictions**, as expected theoretically. The advantage of QR is purely in numerical stability, not in output.

---

## Discussion

- R² = 0.4032 indicates the linear model captures a meaningful but partial share of wine quality variance. The remaining unexplained variance likely reflects nonlinear and subjective factors.
- **Alcohol** and **sulphates** contribute most positively to predicted quality.
- **Volatile acidity** has the strongest negative influence.

---

## Conclusion

QR factorization is the preferred method for solving OLS in practice: it produces the same solution as the Normal Equations while offering significantly better numerical stability. This project demonstrates how choosing the right linear algebra technique matters even for seemingly simple regression tasks.

---

## Dependencies

- [NumPy](https://numpy.org)
- [pandas](https://pandas.pydata.org)
- [scikit-learn](https://scikit-learn.org)
- [Matplotlib](https://matplotlib.org)

---

## References

1. Cortez, P. et al. (2009). *Modeling wine preferences by data mining.* Decision Support Systems.
2. Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations.*
3. Pedregosa, F. et al. (2011). *Scikit-learn: Machine Learning in Python.* JMLR.
4. UCI Machine Learning Repository. [archive.ics.uci.edu](https://archive.ics.uci.edu)
