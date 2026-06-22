import keras
from keras.models import Sequential, load_model
from keras.layers import Dense,Input
from keras.utils import to_categorical
from keras.layers import Conv2D, MaxPooling2D, Flatten

import matplotlib.pyplot as plt
from keras.datasets import mnist
import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2' # Suppress TensorFlow logging (1: INFO, 2: WARNING, 3: ERROR)
(x_train, y_train), (x_test, y_test) = mnist.load_data()
x_train=x_train.reshape(x_train.shape[0],28,28,1).astype('float32')
x_test=x_test.reshape(x_test.shape[0],28,28,1).astype('float32')
#normalize the pixel values to be between 0 and 1
x_train = x_train / 255
x_test = x_test / 255
#convert the target variable to binary categorical variable
y_train = to_categorical(y_train)
y_test = to_categorical(y_test)
num_classes = y_test.shape[1]
print("Number of classes: ", num_classes)

def convolutional_model():
    model = Sequential()
    model.add(Input(shape=(28,28,1)))
    model.add(Conv2D(16, (5,5), strides=(1,1), activation='relu'))
    model.add(MaxPooling2D(pool_size=(2, 2),strides=(2, 2)))
    model.add(Flatten())
    model.add(Dense(100, activation='relu'))
    model.add(Dense(num_classes,activation='softmax'))

    # compile the model
    model.compile(optimizer='adam',loss='categorical_crossentropy',metrics=['accuracy'])
    return model
# build model
model = convolutional_model()
# fit the model
history = model.fit(x_train, y_train, validation_data=(x_test, y_test), epochs=25, batch_size=1024, verbose=2)
# evaluate the model
scores = model.evaluate(x_test, y_test, verbose=0)
print('Accuracy: {} \n Error: {}'.format(scores[1], 100 - scores[1]*100))