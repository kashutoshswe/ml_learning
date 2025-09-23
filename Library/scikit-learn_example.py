
'''
🤖 Scikit-learn (sklearn)
Machine learning library
What it does:

Simple and efficient machine learning tools
Classification, regression, clustering, dimensionality reduction
Model selection and evaluation

Main Categories:

Supervised Learning: Classification and regression algorithms
Unsupervised Learning: Clustering and dimensionality reduction
Model Selection: Cross-validation, hyperparameter tuning
Preprocessing: Feature scaling, encoding, selection
Metrics: Model evaluation and performance metrics

# Classification
LogisticRegression, SVM, RandomForest, GradientBoosting

# Regression
LinearRegression, Ridge, Lasso, SVR

# Clustering
KMeans, DBSCAN, AgglomerativeClustering

# Dimensionality Reduction
PCA, t-SNE, UMAP

Why it's essential:

User-friendly: Consistent API across all algorithms
Comprehensive: Wide range of algorithms
Well-documented: Excellent documentation and examples
Production-ready: Efficient, well-tested implementations
'''

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Typical workflow
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)