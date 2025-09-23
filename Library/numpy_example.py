'''
NumPy (Numerical Python)
The foundation of scientific computing in Python
What it does:
- Provides powerful N-dimensional array objects (ndarray)
- Fast mathematical operations on arrays - Linear algebra, Fourier transform, random number capabilities

Why it's essential:
- Speed: Operations are implemented in C, much faster than pure Python
- Memory efficient: Stores data in contiguous memory
- Broadcasting: Operations between arrays of different shapes
- Foundation: Other libraries (pandas, scipy, sklearn) are built on NumPy

Common Use Cases:
- Mathematical computations
- Image processing (images as arrays)
- Scientific computing
- Base for other data science libraries

'''

import numpy as np

# Create arrays
arr = np.array([1, 2, 3, 4, 5])
matrix = np.array([[1, 2], [3, 4]])

# Mathematical operations
arr * 2 # Element-wise multiplication
np.dot(matrix, matrix)     # Matrix multiplication
np.mean(arr)               # Statistical functions
np.reshape(arr, (5, 1))
