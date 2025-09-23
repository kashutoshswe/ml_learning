
'''
📈 Matplotlib
Comprehensive plotting library
What it does:

Creates static, animated, and interactive visualizations
Highly customizable plots and charts
Publication-quality figures

Plot Types:

Line plots, scatter plots, bar charts
Histograms, box plots, violin plots
Heatmaps, contour plots, 3D plots
Subplots and multi-panel figures

Why it's essential:

Flexibility: Can create almost any type of plot
Customization: Fine control over every element
Integration: Works well with NumPy and Pandas
Standard: Most widely used plotting library

'''

import numpy as np
import matplotlib.pyplot as plt

# Example data
x = np.arr(1, 5)                 # For scatter and line plots
y = np.arr([1, 4, 2, 3])          # For scatter and line plots

categories = ['A', 'B', 'C', 'D']   # Bar chart categories
values = [10, 15, 7, 12]            # Bar chart values

data = np.random.normal(size=100)   # For histogram and box plot

y1 = np.sin(x)                      # Subplot line plot data
y2 = np.cos(x)                      # Subplot scatter plot data

# Basic plotting
plt.plot([1, 2, 3, 4], [1, 4, 2, 3])
plt.xlabel('X axis')
plt.ylabel('Y axis')
plt.title('My Plot')
plt.show()

# Multiple plot types
plt.scatter(x, y)                  # Scatter plot
plt.show()

plt.bar(categories, values)        # Bar chart
plt.show()

plt.hist(data, bins=20)            # Histogram
plt.show()

plt.boxplot(data)                  # Box plot
plt.show()

# Subplots
fig, (ax1, ax2) = plt.subplots(1, 2)
ax1.plot(x, y1)
ax1.set_title("Line plot")
ax2.scatter(x, y2)
ax2.set_title("Scatter plot")
plt.show()