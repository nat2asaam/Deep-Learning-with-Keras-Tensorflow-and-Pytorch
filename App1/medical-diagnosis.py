import numpy as np
import matplotlib.pyplot as plt
# for medical diagnosis of bi-polar disorder
X=np.array([[0.0,0.0,0.0,0.0,0.0,0.0,0.0],[1.0,0.0,0.0,0.0,0.0,0.0,0.0],[0.0,1.0,0.0,0.0,0.0,0.0,0.0],[0.0,0.0,1.0,0.0,0.0,0.0,0.0],[0.0,0.0,0.0,1.0,0.0,0.0,0.0],[0.0,0.0,0.0,0.0,1.0,0.0,0.0],[0.0,0.0,0.0,0.0,0.0,1.0,0.0],[1.0,1.0,0.0,0.0,0.0,0.0,1.0],[1.0,1.0,1.0,0.0,0.0,0.0,0.0],[1.0,1.0,1.0,1.0,0.0,0.0,0.0],[1.0,1.0,1.0,1.0,1.0,0.0,0.0],[1.0,1.0,1.0,1.0,1.0,1.0,0.0],[1.0,1.0,1.0,1.0,1.0,1.0,1.0]]).T
d=np.array([[0.000,0.143,0.143,0.143,0.143,0.143,0.143,0.286,0.429,0.571,0.714,0.857,1.000]])
def initialize_network_parameters():
    inputSize=7 # number of input neurons
    hiddenSize=3 # number of hidden neurons
    outputSize=1 # number of output neurons  
    lr=0.01 # learning rate
    epochs=1000000 # number of epochs
    w1=np.random.rand(hiddenSize,inputSize) * 2-1 # weights for input to hidden layer
    b1=np.random.rand(hiddenSize,1) * 2-1 # bias for hidden layer
    w2=np.random.rand(outputSize,hiddenSize) * 2-1 # weights for hidden to output layer
    b2=np.random.rand(outputSize,1) * 2-1 # bias for output layer
    return w1,b1,w2,b2,lr,epochs
w1,b1,w2,b2,lr,epochs=initialize_network_parameters()
error_list = []
# train the network
for epoch in range(epochs):
    # forward pass
    z1=np.dot(w1,X)+b1 # weighted sum for hidden layer
    a1=1.0/(1.0+np.exp(-z1)) # sigmoid activation for hidden layer

    z2=np.dot(w2,a1)+b2 # weighted sum for output layer
    a2=1.0/(1.0+np.exp(-z2)) # sigmoid activation for output layer
    # compute error
    error=d-a2

    # backpropagation
    dz2=error*a2*(1-a2) # derivative of output layer (sigmoid)

    da1=np.dot(w2.T,dz2)
    dz1=da1* (a1*(1-a1)) # derivative of sigmoid for hidden layer

    # update weights and biases
    w2+=lr*np.dot(dz2,a1.T) # update weights for hidden to output layer
    b2+=lr*np.sum(dz2,axis=1,keepdims=True)# update bias for output layer
    w1+=lr*np.dot(dz1,X.T) # update weights for input to hidden layer
    b1+=lr*np.sum(dz1,axis=1,keepdims=True) # update bias for hidden layer
    if (epoch + 1) % 10000 == 0:
        print("Epoch: %d, Average Error: %0.05f" % (epoch + 1, np.average(np.abs(error))))
        error_list.append(np.average(abs(error)))

 # Testing the trained network
z1 = np.dot(w1, X) + b1  # Weighted sum for hidden layer
a1 = 1 / (1 + np.exp(-z1))  # Sigmoid activation for hidden layer

z2 = np.dot(w2, a1) + b2  # Weighted sum for output layer
a2 = 1 / (1 + np.exp(-z2))  # Sigmoid activation for output layer

# Print results
print('Final output after training:', a2)
print('Ground truth', d)
print('Error after training:', error)
print('Average error: %0.05f'%np.average(abs(error)))

# Plot error
plt.plot(error_list)
plt.title('Error')
plt.xlabel('Epochs')
plt.ylabel('Error')
plt.show()
