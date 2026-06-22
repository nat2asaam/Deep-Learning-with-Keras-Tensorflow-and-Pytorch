import tensorflow as tf
from tensorflow.keras.layers import Layer, Softmax
from tensorflow.keras.models import Sequential
from tensorflow.keras.utils import plot_model
import numpy as np
class CustomDenseLayer(Layer):
    def __init__(self, units=128):
        super(CustomDenseLayer, self).__init__()
        self.units = units
    def build(self, input_shape):
        self.w = self.add_weight(shape=(input_shape[-1],self.units),initializer="random_normal",trainable=True)
        self.b=self.add_weight(shape=(self.units,),initializer="zeros",trainable="True")
    def call(self, inputs):
        return tf.nn.relu(tf.matmul(inputs, self.w) + self.b)

model = Sequential([
    CustomDenseLayer(128),
    CustomDenseLayer(10),
    Softmax()
])

model.compile(optimizer="adam", loss="categorical_crossentropy")
print("Model summary before building")
model.summary()
print("\nModel summary after building")
model.build((1000,20))
model.summary()

x_train = np.random.random((1000,20))
y_train = np.random.randint(10,size=(1000,1))
y_train = tf.keras.utils.to_categorical(y_train, num_classes=10)
model.fit(x_train, y_train, epochs=10, batch_size=32)

x_test = np.random.random((200,20))
y_test = np.random.randint(10,size=(200,1))
y_test = tf.keras.utils.to_categorical(y_test)
loss = model.evaluate(x_test, y_test)
print(f"Test loss: {loss}")
# plot_model(model,to_file="lab2_model_architecture.png",show_shapes=True, show_layer_names=True)