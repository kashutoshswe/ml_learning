'''
🧪 SciPy (Scientific Python)
Scientific computing library
What it does:

Advanced mathematical functions
Optimization, signal processing, statistics
Builds on NumPy with specialized algorithms

Main Subpackages:

scipy.stats: Statistical functions and tests
scipy.optimize: Optimization algorithms
scipy.linalg: Linear algebra routines
scipy.signal: Signal processing
scipy.sparse: Sparse matrices
scipy.interpolate: Interpolation functions

Why it's essential:

Advanced math: Functions not in base NumPy
Specialized algorithms: Optimized implementations
Scientific workflows: Statistical tests, optimization
Research: Commonly used in scientific computing
'''

import numpy as np
from scipy import stats, optimize, linalg

# Example data for statistical tests
np.random.seed(0)
group1 = np.random.normal(loc=5, scale=1, size=20)
group2 = np.random.normal(loc=5.5, scale=1, size=20)
x = np.arange(20)
y = 2 * x + np.random.normal(size=20)

# Statistical tests
ttest_result = stats.ttest_ind(group1, group2)    # T-test
corr_coef, p_value = stats.pearsonr(x, y)         # Correlation

# Example function for optimization and curve fitting
def func(x, a=1, b=1):
    return a * x + b

x_data = np.linspace(0, 10, 100)
y_data = func(x_data, a=2, b=3) + np.random.normal(size=100)

x0 = [1, 1]  # Initial guess for parameters

# Optimization
minimize_result = optimize.minimize(lambda params: np.sum((func(x_data, *params) - y_data)**2), x0)  # Function minimization
params_opt, params_cov = optimize.curve_fit(func, x_data, y_data)    # Curve fitting

# Linear algebra
A = np.array([[3, 2], [1, 2]])
b = np.array([2, 0])
matrix = np.array([[1, 2], [3, 4]])

sol = linalg.solve(A, b)         # Solve linear system
eigvals, eigvecs = linalg.eig(matrix)    # Eigenvalues/vectors
