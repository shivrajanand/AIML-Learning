import numpy as np

class Optimizer_SGD:
    def __init__(self, lr=1, decay=0, momentum=0):
        self.learning_rate = lr
        self.current_learning_rate = lr
        self.decay = decay
        self.iterations = 0
        self.momentum = momentum
        
        
    def pre_update_params(self):
        if self.decay:
            self.current_learning_rate = self.learning_rate/(1+(self.decay*self.iterations))      
            
      
    def update_params(self, layer):
        if self.momentum:
            if not hasattr(layer, 'weight_momentum'):
                layer.weight_momentum = np.zeros_like(layer.weights)
                layer.bias_momentum = np.zeros_like(layer.bias)
            
            weight_updates = self.momentum*layer.weight_momentum - self.current_learning_rate*layer.grad_weights
            layer.weight_momentum =  weight_updates
            
            bias_updates = self.momentum*layer.bias_momentum - self.current_learning_rate*layer.grad_biases
            layer.bias_momentum =  bias_updates
            
        else:
            weight_updates = -self.current_learning_rate*layer.grad_weights
            bias_updates = -self.current_learning_rate*layer.grad_biases
            
        
        layer.weights += weight_updates
        layer.bias += bias_updates   
        
        
    def post_update_params(self):
        self.iterations += 1

class Optimizer_AdaGrad:
    def __init__(self, lr=1, decay=0, epsilon=1e-7):
        self.learning_rate = lr
        self.current_learning_rate = lr
        self.decay = decay
        self.iterations = 0
        self.epsilon = epsilon
        
        
    def pre_update_params(self):
        if self.decay:
            self.current_learning_rate = self.learning_rate/(1+(self.decay*self.iterations))      
            
      
    def update_params(self, layer):
        if not hasattr(layer, 'weight_cache'):
            layer.weight_cache = np.zeros_like(layer.weights)
            layer.bias_cache = np.zeros_like(layer.bias)
            
        layer.weight_cache += layer.grad_weights**2
        layer.bias_cache += layer.grad_biases**2
        
        layer.weights += -(self.current_learning_rate*layer.grad_weights)/(np.sqrt(layer.weight_cache)+self.epsilon)
        layer.bias += -(self.current_learning_rate*layer.grad_biases)/(np.sqrt(layer.bias_cache)+self.epsilon)

    def post_update_params(self):
        self.iterations += 1

class Optimizer_RMS_PROP:
    def __init__(self, lr=1, decay=0, epsilon=1e-7, rho=0.9):
        self.learning_rate = lr
        self.current_learning_rate = lr
        self.decay = decay
        self.iterations = 0
        self.epsilon = epsilon
        self.rho = rho
        
        
    def pre_update_params(self):
        if self.decay:
            self.current_learning_rate = self.learning_rate/(1+(self.decay*self.iterations))      
            
      
    def update_params(self, layer):
        if not hasattr(layer, 'weight_cache'):
            layer.weight_cache = np.zeros_like(layer.weights)
            layer.bias_cache = np.zeros_like(layer.bias)
            
        layer.weight_cache = self.rho*layer.weight_cache + (1-self.rho)*(layer.grad_weights**2)
        layer.bias_cache = self.rho*layer.bias_cache + (1-self.rho)*(layer.grad_biases**2)
        
        layer.weights += -(self.current_learning_rate*layer.grad_weights)/(np.sqrt(layer.weight_cache)+self.epsilon)
        layer.bias += -(self.current_learning_rate*layer.grad_biases)/(np.sqrt(layer.bias_cache)+self.epsilon)

    def post_update_params(self):
        self.iterations += 1

class Adam_Optimizer:
    def __init__(self, lr=0.001, decay=0, epsilon=1e-7, beta1=0.9, beta2=0.999):
        self.learning_rate = lr
        self.current_learning_rate = lr
        self.decay = decay
        self.iterations = 0
        self.epsilon = epsilon
        self.beta1 = beta1
        self.beta2 = beta2

    def pre_update_params(self):
        if self.decay:
            self.current_learning_rate = self.learning_rate / (1 + self.decay * self.iterations)

    def update_params(self, layer):
        if not hasattr(layer, "weight_momentums"):
            layer.weight_momentums = np.zeros_like(layer.weights)
            layer.weight_cache = np.zeros_like(layer.weights)
            layer.bias_momentums = np.zeros_like(layer.bias)
            layer.bias_cache = np.zeros_like(layer.bias)

        layer.weight_momentums = (
            self.beta1 * layer.weight_momentums
            + (1 - self.beta1) * layer.grad_weights
        )
        layer.bias_momentums = (
            self.beta1 * layer.bias_momentums
            + (1 - self.beta1) * layer.grad_biases
        )

        weight_momentums_corrected = (
            layer.weight_momentums / (1 - self.beta1 ** (self.iterations + 1))
        )
        bias_momentums_corrected = (
            layer.bias_momentums / (1 - self.beta1 ** (self.iterations + 1))
        )

        layer.weight_cache = (
            self.beta2 * layer.weight_cache
            + (1 - self.beta2) * (layer.grad_weights ** 2)
        )
        layer.bias_cache = (
            self.beta2 * layer.bias_cache
            + (1 - self.beta2) * (layer.grad_biases ** 2)
        )

        weight_cache_corrected = (
            layer.weight_cache / (1 - self.beta2 ** (self.iterations + 1))
        )
        bias_cache_corrected = (
            layer.bias_cache / (1 - self.beta2 ** (self.iterations + 1))
        )

        layer.weights -= (
            self.current_learning_rate
            * weight_momentums_corrected
            / (np.sqrt(weight_cache_corrected) + self.epsilon)
        )
        layer.bias -= (
            self.current_learning_rate
            * bias_momentums_corrected
            / (np.sqrt(bias_cache_corrected) + self.epsilon)
        )

    def post_update_params(self):
        self.iterations += 1
