from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, BatchNormalization
import numpy as np
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="tensorflow")
input_layer = Input(shape=(20,))
print(input_layer)
hidden_layer1 = Dense(64, activation="relu")(input_layer)
batch_norm_layer=BatchNormalization()(hidden_layer1)
hidden_layer2 = Dense(64, activation="relu")(batch_norm_layer)
batch_norm_layer2= BatchNormalization()(hidden_layer2)
output_layer = Dense(1, activation="sigmoid")(batch_norm_layer2)
model = Model(inputs=input_layer, outputs=output_layer)
model.summary()
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=['accuracy'])
x_train = np.random.rand(1000, 20)
y_train = np.random.rand(1000, 1)
model.fit(x_train, y_train, epochs=10, batch_size=32)
x_test = np.random.rand(200, 20)
y_test = np.random.rand(200, 1)
loss, accuracy = model.evaluate(x_test, y_test)
print("Loss is {} and Accuracy is {} ".format(loss, accuracy))
