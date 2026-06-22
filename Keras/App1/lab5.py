import keras
from keras.models import Sequential, load_model
from keras.layers import Dense,Input
from keras.utils import to_categorical
import matplotlib.pyplot as plt
from keras.datasets import mnist

(x_train, y_train), (x_test, y_test) = mnist.load_data()
print("Training data shape: ", x_train.shape)
print("Testing data shape: ", x_test.shape)
plt.imshow(x_train[0])
#flatten the images into one dimensional array 1*28*28=784
num_pixel= x_train.shape[1] * x_train.shape[2] # the size of 1 dimensional vector
x_train = x_train.reshape(x_train.shape[0], num_pixel).astype('float32') # flatten training images
x_test = x_test.reshape(x_test.shape[0], num_pixel).astype('float32') # flatten testing images
#normalize the pixel values to be between 0 and 1
x_train = x_train / 255
x_test = x_test / 255

#convert the target variable to categorical variable
y_train = to_categorical(y_train)
y_test = to_categorical(y_test)

num_classes = y_test.shape[1]
print("Number of classes: ", num_classes)

def classification_model():
    model = Sequential()
    model.add(Input(shape=(num_pixel,)))
    model.add(Dense(num_pixel, activation='relu'))
    model.add(Dense(100, activation='relu'))
    model.add(Dense(num_classes, activation='softmax'))
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model
def classification_model2():
    model = Sequential()
    model.add(Input(shape=(num_pixel,)))
    model.add(Dense(num_pixel, activation='relu'))
    model.add(Dense(100, activation='relu'))
    model.add(Dense(200, activation='relu'))
    model.add(Dense(100, activation='relu'))
    model.add(Dense(num_classes, activation='softmax'))
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model
def load_classification_model():
    model = load_model('mnist_classification_model.h5')
    return model

#model=classification_model2()
#history=model.fit(x_train, y_train, validation_data=(x_test, y_test), epochs=10, verbose=2)
#scores=model.evaluate(x_test, y_test, verbose=0)
#print('Accuracy: {} \n Error: {}'.format(scores[1], 1 - scores[1]))   
#model.save('mnist_classification_model.h5')

model=load_classification_model()
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
history=model.fit(x_train, y_train, validation_data=(x_test, y_test), epochs=15, verbose=2)
scores=model.evaluate(x_test, y_test, verbose=0)
print('Accuracy: {} \n Error: {}'.format(scores[1], 1 - scores[1]))   
model.save('mnist_classification_model.h5')