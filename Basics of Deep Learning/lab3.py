import numpy as np
import matplotlib.pyplot as plt
def sigmoid(z):
    return 1 / (1 + np.exp(-z))
def sigmoid_derivative(z):
    return sigmoid(z) * (1 - sigmoid(z))
def relu(z):
    return np.maximum(0, z)
def relu_derivative(z):
    return np.where(z > 0, 1, 0)
def tanh(z):
    return np.tanh(z)
def tanh_derivative(z):
    return 1 - np.tanh(z) ** 2
z=np.linspace(-10,10,400)
sigmoid_grad=sigmoid_derivative(z)
relu_grad=relu_derivative(z)

plt.figure(figsize=(12, 6))
#ploat sigmoid and its gradient
plt.subplot(1, 2, 1)
plt.plot(z,sigmoid(z), label='Sigmoid Activation',color='b')
plt.plot(z, sigmoid_grad, label='Sigmoid Gradient',color='r',linestyle='--')
plt.title('Sigmoid Activation and Gradient')
plt.xlabel('Input Value (z)')
plt.ylabel('Activation / Gradient')
plt.legend()
#plot relu and its gradient
plt.subplot(1, 2, 2)
plt.plot(z, relu(z), label='ReLU Activation',color='g')
plt.plot(z, relu_grad, label='ReLU Gradient',color='r',linestyle='--')
plt.title('ReLU Activation and Gradient') 
plt.xlabel('Input Value (z)')
plt.ylabel('Activation / Gradient')
plt.legend()

plt.tight_layout()
plt.show()

z2=np.linspace(-5,5,100)
tanh_grad=tanh_derivative(z2)
relu_grad2=relu_derivative(z2)  
plt.figure(figsize=(12, 6))
#plot tanh and its gradient
plt.subplot(1, 2, 1)
plt.plot(z2,tanh(z2), label='Tanh Activation',color='m')
plt.plot(z2, tanh_grad, label='Tanh Gradient',color='r',linestyle='--')
plt.title('Tanh Activation and Gradient')
plt.xlabel('Input Value (z)')
plt.ylabel('Activation / Gradient')
plt.legend()
#plot relu and its gradient
plt.subplot(1, 2, 2)
plt.plot(z2, relu(z2), label='ReLU Activation',color='g')
plt.plot(z2, relu_grad2, label='ReLU Gradient',color='r',linestyle='--')
plt.title('ReLU Activation and Gradient')
plt.xlabel('Input Value (z)')
plt.ylabel('Activation / Gradient')
plt.legend()

plt.tight_layout()
plt.show()