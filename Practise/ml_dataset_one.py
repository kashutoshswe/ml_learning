import seaborn as sns
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler

# Load the Iris dataset
iris = pd.read_csv('/kaggle/input/iris-flower-dataset/IRIS.csv')
iris.head()

Species = iris['species'].value_counts().reset_index()
Species

plt.figure(figsize=(8,8))
plt.pie(Species['count'],labels=['Iris-setosa','Iris-versicolor','Iris-virginica'],autopct='%1.3f%%',explode=[0,0,0])
plt.legend(loc='upper left')
plt.show()

#Scatter plot of different species
sns.FacetGrid(iris, hue ='species', height = 4).map(plt.scatter,"petal_length","sepal_width").add_legend()
plt.show()

iris.isnull().sum()
iris['species'].value_counts()

# Split data to be used in the models
# Create matrix of features
x = iris.drop('species', axis = 1) # grabs everything else but 'Price'

# Create target variable
y = iris['species'] # y is the column we're trying to predict

# Standardize the features
scaler = StandardScaler().fit(x)
x_transform = scaler.transform(x)

# import labelencoder from sklearn
from sklearn.preprocessing import LabelEncoder

# Encode the target variable
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

# One-hot encode the target labels
y_onehot = tf.keras.utils.to_categorical(y_encoded)

# Split the data into training and testing sets
x_train, x_test, y_train, y_test = train_test_split(x_transform, y_onehot, test_size=0.10, random_state=101)

# Define the input size for each data sample
input_size = x_train.shape[1]

iris.shape

# Define the input size for each data sample (e.g., image pixels)
input_size = 4

# Specify the number of data samples to process in each batch
batch_size = 10

# Define the number of neurons in the first hidden layer
hidden1 = 100

# Define the number of neurons in the second hidden layer
hidden2 = 50


# Define the total number of classes/categories in the dataset
classes = 3

# Set the number of complete passes through the dataset during training
epochs = 70


