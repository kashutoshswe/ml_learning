#Machine Learning Basics
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, mean_squared_error
from sklearn.datasets import make_classification, make_regression
import matplotlib.pyplot as plt

# Example 1: Linear Regression
print("\n1. Linear Regression Example:")
X_reg, y_reg = make_regression(n_samples=100, n_features=1, noise=10, random_state=42)

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)

# Train the model
model_reg = LinearRegression()
model_reg.fit(X_train, y_train)

# Make predictions
y_pred_reg = model_reg.predict(X_test)

# Evaluate
mse = mean_squared_error(y_test, y_pred_reg)
print(f"Mean Squared Error: {mse:.2f}")

# Visualize results
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.scatter(X_train, y_train, alpha=0.7, label='Training data')
plt.scatter(X_test, y_test, alpha=0.7, label='Test data', color='red')
plt.plot(X_test, y_pred_reg, color='green', linewidth=2, label='Predictions')
plt.title('Linear Regression Results')
plt.legend()

# Example 2: Classification
print("\n2. Classification Example:")
X_clf, y_clf = make_classification(n_samples=200, n_features=2, n_redundant=0,
                                  n_informative=2, random_state=42, n_clusters_per_class=1)

# Split and train
X_train_clf, X_test_clf, y_train_clf, y_test_clf = train_test_split(
    X_clf, y_clf, test_size=0.2, random_state=42)

# Train Random Forest
model_clf = RandomForestClassifier(n_estimators=100, random_state=42)
model_clf.fit(X_train_clf, y_train_clf)

# Predict and evaluate
y_pred_clf = model_clf.predict(X_test_clf)
accuracy = accuracy_score(y_test_clf, y_pred_clf)
print(f"Classification Accuracy: {accuracy:.2f}")

# Visualize classification results
plt.subplot(1, 2, 2)
colors = ['red', 'blue']
for i in range(2):
    mask = y_test_clf == i
    plt.scatter(X_test_clf[mask, 0], X_test_clf[mask, 1],
               c=colors[i], alpha=0.7, label=f'Class {i}')
plt.title('Classification Data')
plt.legend()

plt.tight_layout()
plt.show()