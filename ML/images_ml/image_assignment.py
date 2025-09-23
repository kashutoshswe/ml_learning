import numpy as np
from PIL import Image
import os
from tensorflow.keras.layers import Dense, Input, Flatten
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.vgg16 import preprocess_input
from tensorflow.keras.applications import VGG16
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
image_generator = ImageDataGenerator(preprocessing_function = preprocess_input)
dataset = image_generator.flow_from_directory(
directory = '/content/drive/MyDrive/Transfer Learning Talk/Osteoporosis Dataset',
target_size = (224,224),
batch_size = 30,
shuffle = True
)

print("Number of batches:", len(dataset))
print("Number of samples in the dataset:", dataset.samples)
print("Class indices:", dataset.class_indices)

for i, (batch_images, batch_labels) in enumerate(dataset):
    print(f"Batch {i + 1}:")
    print(" Batch shape:", batch_images.shape)
    print(" Label shape:", batch_labels.shape)
    # Add more code here if you want to inspect the actual content of the batches
    # For example, you can print the first image in the batch:
    # print(" First image in the batch:")
    # print(batch_images[0])
    if i == 2: # Stop after printing the first 3 batches for demonstration purposes
        break

# Assuming dataset is an iterator providing batches (x_batch, y_batch)
# Adjust this based on the actual structure of your dataset
# Collect all batches
x,y = [], []
for _ in range(len(dataset)):
    x_batch, y_batch = next(dataset)
    x.append(x_batch)
    y.append(y_batch)
    # Concatenate batches to obtain all data
    x = np.concatenate(x, axis=0)
    y = np.concatenate(y, axis=0)
    # Split the dataset into training and testing sets
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
    print(len(x))
    print(len(y))
    print(x_train.shape)
    print(y_train.shape)
    print(x_test.shape)
    print(y_test.shape)


image_input = Input(shape=(224, 224, 3))
model = VGG16(
include_top=True,
weights='imagenet',
input_tensor=image_input,
input_shape=None,
)
model.summary()

last_layer = model.get_layer('flatten').output
additional_layer1 = Dense(512, activation = 'relu', name='second_last')(last_layer)
additional_layer2 = Dense(2, activation='softmax', name='output')(additional_layer1)
custom_model = Model(image_input,additional_layer2)
custom_model.summary()

for layer in custom_model.layers[:-2]:
    layer.trainable = False
custom_model.summary()

custom_model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
from keras.callbacks import ModelCheckpoint
filepath="/content/drive/MyDrive/Model Check Points/weights_best_VGG16.hdf5"
checkpoint = ModelCheckpoint(filepath, monitor='val_accuracy', verbose=1, save_best_only=True, mode='max')
callbacks_list = [checkpoint]
history = custom_model.fit(x_train, y_train, validation_split=0.2, epochs=1, batch_size=16,callbacks=callbacks_list)

custom_model.load_weights(filepath)
# Evaluate the model on the testing set
test_loss, test_accuracy = custom_model.evaluate(x_test, y_test)
print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy:.4f}")

from sklearn import metrics
predictions_test = custom_model.predict(x_test)
# print(predictions_test.shape)
# print(predictions_test)
# This line creates an array y_pred with the same shape as predictions_test but filled with zeros.
y_pred = np.zeros_like(predictions_test)
# Now, y_pred array will be used to convert the predicted probabilities into binary predictions.
# In other words, for each row, it indicates which column has the highest probability and convert in into 1.
y_pred[np.arange(len(predictions_test)), predictions_test.argmax(1)] = 1
print(metrics.classification_report(y_test,y_pred))

# Extract features from VGG16
final_layer = custom_model.get_layer('block5_pool').output
vgg16_base = Model(inputs=custom_model.input, outputs=final_layer)
vgg16_base.summary()
X_train_features = vgg16_base.predict(x_train)
X_test_features = vgg16_base.predict(x_test)
print(X_train_features.shape)
print(X_test_features.shape)

X_train_features_flat = X_train_features.reshape(X_train_features.shape[0], -1)
X_test_features_flat = X_test_features.reshape(X_test_features.shape[0], -1)
y_train_flattened = y_train.argmax(axis=1)
y_test_flattened = y_test.argmax(axis=1)
print(X_train_features_flat.shape)
print(X_test_features_flat.shape)
print(y_train_flattened.shape)
print(y_test_flattened.shape)

# Train a Decision Tree classifier
from sklearn.tree import DecisionTreeClassifier
decision_tree = DecisionTreeClassifier()
decision_tree.fit(X_train_features_flat, y_train)
decision_tree_predictions = decision_tree.predict(X_test_features_flat)
# Calculate accuracy
decision_tree_accuracy = accuracy_score(y_test, decision_tree_predictions)
print("Decision Tree Accuracy:", decision_tree_accuracy)

from sklearn.ensemble import GradientBoostingClassifier
gradient = GradientBoostingClassifier(n_estimators=100,max_depth=None,min_samples_split=2, random_state=0)
gradient.fit(X_train_features_flat, y_train)
y_pred_gradient = gradient.predict(X_test_features_flat)
print("Gradient Boosting")
print("Accuracy score =", accuracy_score(y_test, decision_tree_predictions))
print(metrics.classification_report(y_test, decision_tree_predictions ))

