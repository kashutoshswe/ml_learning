import math

# Variables in Python
name = "Alice"
age = 25
height = 5.6
is_student = True
print(f"Name: {name}, Age: {age}, Height: {height}, Student: {is_student}")

#Lists in Python
numbers = [1, 2, 3, 4, 5]
fruits = ['Apple', 'Banana', 'Orange']
print(numbers[:2])

#Operations on List
squares = [x**2 for x in numbers]
print(squares)

even_numbers = [x for x in numbers if x%2==0]
print(even_numbers)

#Functions in Python
def calculate_mean(data):
    return sum(data)/len(data)

def normalize_data_z_normalization(data):
    mean = calculate_mean(data)
    variance = sum([(x-mean)**2 for x in data])/(len(data))
    standard_deviation_value = math.sqrt(variance)
    return [round(((x-mean)/standard_deviation_value), 2) for x in data]

sample_data = [10, 20, 30, 40, 50]
print("Mean = {}", calculate_mean(sample_data))
print("Normalized Data {}", normalize_data_z_normalization(sample_data))

import numpy as np
print("Numpy for Data Manipulation")

arr = np.array([10, 20, 30, 40, 50])
matrix = np.array([[1,2,3], [4,5,6],[7,8,9]])

print(arr)
print(matrix)

arr_normalized = (arr - np.mean(arr)) / np.std(arr)
print("Normalised Data Using Numpy {}", [round(x,2) for x in arr_normalized])

#Matrix Operations
transposed_matrix = matrix.T
print(transposed_matrix)

#Data Visualization
print("We will see how to visualize the data")
import matplotlib.pyplot as plt

x = np.linspace(0, 1000, 10)
y1 = np.sin(x)
y2 = np.cos(x)

plt.figure(figsize=(10,6))
plt.subplot(1,2,1)

plt.plot(x, y1, label = 'sin(x)', color='blue', linewidth=2, antialiased=True)
plt.plot(x, y2, label = 'cos(x)', color='red', linewidth=2, antialiased=True)
plt.title('Trigonometric Functions')
plt.xlabel('x')
plt.ylabel('y')

plt.legend()
plt.grid(True)
# plt.show()

#Scatter Plot Example
np.random.seed(50)
x_scatter = np.random.randn(50)
y_scatter = 2*x_scatter + np.random.randn(50) * 0.5

plt.subplot(1,2,2)
plt.scatter(x_scatter, y_scatter, alpha=0.7)
plt.title("Sample Data Distribution")
plt.xlabel('X Values')
plt.ylabel('Y Values')
plt.grid(True)

plt.tight_layout()
plt.show()





















