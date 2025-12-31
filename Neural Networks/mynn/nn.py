import numpy as np

class Dense_Layer:
    def __init__(self, n_inputs, n_neurons, weight_regularizer_l1, weight_regularizer_l2, bias_regularizer_l1, bias_regularizer_l2):
        self.weights = np.random.randn(n_inputs, n_neurons)*np.sqrt(2 / n_inputs)
        self.bias = np.zeros((1, n_neurons))
        
        self.weight_regularizer_l1=weight_regularizer_l1
        
    def forward(self, inputs):
        inputs = np.asarray(inputs)
        if inputs.ndim == 1:
            inputs = inputs.reshape(1, -1)
        self.inputs = inputs
        self.output = inputs @ self.weights + self.bias
        return self.output

    
    
    def backward(self, dvalues):
        self.grad_weights = np.dot(self.inputs.T, dvalues)
        self.grad_biases = np.sum(dvalues, axis=0, keepdims=True)
        self.grad_inputs = np.dot(dvalues, self.weights.T)
        
    
    