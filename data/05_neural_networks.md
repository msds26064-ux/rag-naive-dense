# Neural Networks and Deep Learning

An artificial neural network is made of layers of connected units called neurons. Each neuron computes a weighted sum of its inputs, adds a bias, and passes the result through a non-linear activation function. Common activation functions are ReLU, which outputs max(0, x); the sigmoid, which squashes values into the range 0 to 1; and tanh, which squashes values into the range -1 to 1.

A network with one or more hidden layers between input and output is called a multilayer perceptron. Networks are trained with backpropagation, which uses the chain rule to compute the gradient of the loss with respect to every weight, combined with an optimiser such as stochastic gradient descent (SGD) or Adam. The learning rate controls the size of each update; too high a learning rate makes training diverge, too low makes it painfully slow.

Convolutional neural networks (CNNs) are designed for grid-like data such as images. Convolutional layers slide small learnable filters across the input to detect local patterns like edges and textures, and pooling layers reduce spatial resolution. Recurrent neural networks (RNNs) and their variants LSTM and GRU process sequences one step at a time while keeping a hidden state.

The Transformer architecture, introduced in the 2017 paper "Attention Is All You Need", replaced recurrence with self-attention. Self-attention lets every token in a sequence weigh its relationship to every other token in parallel. Transformers are the foundation of large language models (LLMs) such as GPT, LLaMA and Claude, and of encoder models such as BERT, which are widely used to produce text embeddings.

Training deep networks benefits from batch normalisation, dropout, careful weight initialisation, and large amounts of data, usually processed on GPUs.
