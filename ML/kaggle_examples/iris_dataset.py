from sklearn.datasets import load_iris
iris_dataset = load_iris()

print("Keys of the Dataset", iris_dataset.keys())
print("Target Names ", iris_dataset['target_names'])
print("Feature Names ", iris_dataset['feature_names'])
print("Shape of the data", iris_dataset['data'].shape)

df = iris_dataset['data']
target_df = iris_dataset['target']
print("Head of the data", df[:5])

from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(df, target_df, random_state=0)

print("X Train Shape", x_train.shape)
print("Y Train Shape", y_train.shape)

import pandas as pd
import mglearn
import matplotlib as mpl

# create dataframe from data in X_train
# label the columns using the strings in iris_dataset.feature_names
iris_dataframe = pd.DataFrame(x_train, columns=iris_dataset.feature_names)
# create a scatter matrix from the dataframe, color by y_train
pd.plotting.scatter_matrix(iris_dataframe, c=y_train, figsize=(15, 15), marker='o', hist_kwds={'bins': 20}, s=60, alpha=.8, cmap="plasma")

