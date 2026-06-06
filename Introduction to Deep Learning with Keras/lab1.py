import numpy as np
from random import seed
def initialize_network(num_inputs,num_hidden_layers,num_node_hidden,num_nodes_output):
    # Initialize weights and biases for each layer
    num_nodes_previous=num_inputs
    network={}
    for layer in range(num_hidden_layers +1):
        if(layer==num_hidden_layers):
            layer_name = "output"
            num_nodes=num_nodes_output
        else:
            layer_name = f"layer_{layer+1}"
            num_nodes=num_node_hidden[layer]
        network[layer_name] = {}
        for node in range(num_nodes):
            node_name = f"node_{node+1}"
            network[layer_name][node_name] = {
                'weigths': np.around(np.random.uniform(size=num_nodes_previous), decimals=2),
                'bias': np.around(np.random.uniform(size=1), decimals=2)
            } 
        num_nodes_previous=num_nodes 
    return network 
def compute_weighted_sum(inputs, weights, bias):
    return np.sum(inputs * weights) + bias
def node_activation(weighted_sum):
    return 1.0 /(1.0 + np.exp(-weighted_sum))
def forward_propagate(network, inputs):
    layer_inputs=list(inputs)
    for layer in network:
        layer_data=network[layer]
        layer_outputs=[]
        for layer_node in layer_data:
            node_data=layer_data[layer_node]
            node_output=node_activation(compute_weighted_sum(layer_inputs, node_data['weigths'], node_data['bias']))
            layer_outputs.append(np.around(node_output[0], decimals=4))
        if(layer!='output'):
            print('The output of nodes in hidden layer number {} is: {}'.format(layer.split('_')[1], layer_outputs))
        layer_inputs=layer_outputs
    network_predictions=layer_outputs
    return network_predictions
np.random.seed(12)
inputs=np.around(np.random.uniform(size=5), decimals=2)
print('The input are: {}'.format(inputs))
small_network=initialize_network(5,3,[3,2,3],1)
print(small_network)
# weights=small_network['layer_1']['node_1']['weigths']
# bias=small_network['layer_1']['node_1']['bias']
# weighted_sum=compute_weighted_sum(inputs, weights, bias)
# activation=node_activation(weighted_sum[0])
# print('The weighted sum for layer 1 node 1 is: {}'.format(weighted_sum[0]))
# print('The activation for layer 1 node 1 is: {}'.format(activation))`
network_predictions=forward_propagate(small_network, inputs)
print('The output of the network is: {}'.format(np.around(network_predictions[0], decimals=2)))
