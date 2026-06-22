from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.utils import to_categorical
import numpy as np
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="tensorflow")
input_layer = Input(shape=(7,))
print(input_layer)
hidden_layer1 = Dense(100, activation="relu")(input_layer)
hidden_layer2 = Dense(100, activation="relu")(hidden_layer1)
output_layer = Dense(2, activation="softmax")(hidden_layer2)
model = Model(inputs=input_layer, outputs=output_layer)
model.summary()
model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=['accuracy'])
X=np.indices((2,)*7).reshape(7,-1).T
X=X.astype(np.float32)
x_train = X
d=np.where(X.sum(axis=1) > 0, 1, 0) 
target=to_categorical(d,2)
d=d.reshape(1,-1)
y_train = target
# print("y_train: "+format(y_train))
model.fit(x_train, y_train, validation_split=0.3, epochs=10, batch_size=32)
random_sample=np.array([[0,1,0,0,0,0,0],[1,0,0,0,0,0,0],[1,1,1,1,1,1,1],[0,1,1,1,1,1,1],[0,0,0,0,0,0,0]])
x_test = random_sample
y_test = np.array([[1],[1],[1],[1],[0]])
y_test=to_categorical(y_test)
print("y_test"+format(y_test))
scores = model.evaluate(x_test, y_test)
print("Accuracy is {} and Error is {} ".format(scores[1], 1-scores[1]))
prediction=model.predict(np.array([[0,0,0,0,0,0,0]]))
print("prediction: "+format(prediction))
