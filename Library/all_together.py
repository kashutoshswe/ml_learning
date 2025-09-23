import pandas as pd

# 1. Load the dataset
df = pd.read_csv('data.csv')

# 2. Numerical operations
import numpy as np
features = np.array(df[['feature1', 'feature2']])

# 3. Statistical analysis
from scipy import stats
correlation, p_value = stats.pearsonr(df['x'], df['y'])

# 4. Visualization
import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(6, 4))
sns.scatterplot(data=df, x='feature1', y='target')
plt.title("Scatterplot of feature1 vs target")
plt.show()

# 5. Machine Learning
from sklearn.ensemble import RandomForestRegressor
model = RandomForestRegressor(random_state=42)
model.fit(features, df['target'])

# Let's get predictions for demonstration
predictions = model.predict(features[:5])

(correlation, p_value, predictions)
print("Correlations = ", correlation)
print("P Value = ", p_value)
print("Predictions", predictions)
