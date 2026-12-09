# Backpropagation & Matrix Calculus Study Guide

## Agenda
1. **Big Picture**
2. **Multivariable Calculus Review**
3. **Neuron as a Function**
4. **Jacobians & NNs**
5. **Gradient Descent**
6. **Backpropagation**
7. **Backpropagation as Matrix Calculus**
   * *All Matrix Calculus is Multivariable Calculus*
   * *Not all Multivariable Calculus is Matrix Calculus*

---

## Notations
* $m$ = size of training set
* $n$ = number of input variables
* $L$ = total number of layers in the neural network
* $l$ = identifier for a specific layer
* $W^l$ = weights connecting into layer $l$ (e.g., $W^2$ goes from layer 1 $\to$ layer 2)
* $b^l$ = bias vector for layer $l$
* $\vec{x}$ = input vector for a training sample
* $x_i$ = a single input feature element within the input vector

---

## Big Picture
* **NNs as Functions:** A neural network is simply a large, nested function composed of smaller differentiable functions.
* **Optimizing the Network:** Our goal is to minimize a cost function by calculating gradients like $\frac{\partial C}{\partial W^l}$ and updating the model parameters.
* **Gradient Descent Geometry:** Gradient descent finds the local minima over a multi-dimensional error surface. Solid geometry, topology, and manifolds describe these structures mathematically.

### Cost Function Surface Visualization
```
    |           |
    |           |
    |           |
    \           /
     \         /
      (       )
       \_   _/
         -.-
```

* **Input Format:** Inputs are represented as high-dimensional vectors:
  $$\vec{x} = \begin{bmatrix} x_1 \\ x_2 \\ x_3 \\ \vdots \\ x_n \end{bmatrix}$$
* **Output:** Depending on the task, the output can be a single scalar (regression), a boolean value (binary classification), or a probability vector representing class probabilities.
* **Historical Context:** Rumelhart, Hinton, and Williams' 1986 paper, *"Learning Representations by Back-propagating Errors"*, popularized this framework and laid the foundation for modern deep learning architectures.

---

## Multivariable Calculus Review

### Gradients ($\mathbb{R}^n \to \mathbb{R}^1$)
Takes a vector of $n$ dimensions and maps it to a single scalar value.  
*Example:*  
$$F(x,y) = x^2 + \cos(y)$$
$$\nabla F(x,y) = \begin{bmatrix} \frac{\partial F}{\partial x} \\ \frac{\partial F}{\partial y} \end{bmatrix} = \begin{bmatrix} 2x \\ -\sin(y) \end{bmatrix}$$

### Jacobians ($\mathbb{R}^n \to \mathbb{R}^m$)
When mapping a vector to another vector, the derivative of every output component with respect to every input component forms the **Jacobian Matrix**.

### Jacobian Chain Rule
Given $\vec{y} = \vec{g}(\vec{x})$ and $\vec{z} = \vec{f}(\vec{y})$:
$$\mathbf{J}_{\vec{f} \circ \vec{g}}(\vec{x}) = \mathbf{J}_{\vec{f}}(\vec{g}(\vec{x})) \cdot \mathbf{J}_{\vec{g}}(\vec{x})$$

---

## Jacobian Chain Rule on Vector-Valued Functions

Let $\vec{F}(\vec{g}(x, y))$ be a composition of functions where:
$$\vec{g}(x, y) = \begin{bmatrix} x^2 + y \\ y^3 \end{bmatrix} = \begin{bmatrix} g_1 \\ g_2 \end{bmatrix}, \quad \vec{x} = \begin{bmatrix} x \\ y
\end{bmatrix}, \quad \vec{F}(\vec{g}) = \begin{bmatrix} \sin(g_1) \\ \ln(g_2) \end{bmatrix}$$

```
  [x, y] ----( g )----> [g_1, g_2] ----( F )----> [F_1, F_2]
             J_g                     J_F
```

Using the Jacobian Product Rule:
$$\mathbf{J}_{\vec{F}}(\vec{g}(x, y)) = \mathbf{J}_{\vec{F}}(\vec{g}) \cdot \mathbf{J}_{\vec{g}}(x, y)$$
$$\mathbf{J}_{\vec{F}}(\vec{g}(x, y)) = \begin{bmatrix} \frac{\partial F_1}{\partial g_1} & \frac{\partial F_1}{\partial g_2} \\ \frac{\partial F_2}{\partial g_1} & \frac{\partial F_2}{\partial g_2} \end{bmatrix} \cdot \begin{bmatrix} \frac{\partial g_1}{\partial x} & \frac{\partial g_1}{\partial y} \\ \frac{\partial g_2}{\partial x} & \frac{\partial g_2}{\partial y} \end{bmatrix}$$
$$\mathbf{J}_{\vec{F}}(\vec{g}(x, y)) = \begin{bmatrix} \cos(g_1) & 0 \\ 0 & \frac{1}{g_2} \end{bmatrix} \begin{bmatrix} 2x & 1 \\ 0 & 3y^2 
\end{bmatrix} = \begin{bmatrix} 2x \cos(x^2 + y) & \cos(x^2 + y) \\ 0 & \frac{3}{y} \end{bmatrix}$$

---

## Neuron as a Function (Feed Forward)

Inputs are scaled by their weights, summed together with a bias, and passed through an activation function:

```
  x_1 ---- w_1 ----\
  x_2 ---- w_2 -----
  x_3 ---- w_3 ------> [ Neuron ] --> sigma( sum(x_i * w_i) + b )
  ...      ...      /
  x_n ---- w_n ----/
```

### Weighted Sum and Activation
$$\mathbf{z} = \sum_{i=1}^{n} w_i x_i + b = \vec{w}^T \vec{x} + b$$
$$\mathbf{a} = \sigma(\mathbf{z})$$

* **Activation Functions:**
  * **Sigmoid:** $\sigma(z) = \frac{1}{1 + e^{-z}}$ (traditionally popular, but suffers from vanishing gradients).
  * **ReLU (Rectified Linear Unit):** Extremely popular in deep learning.
    $$f(x) = \max(0, x) = \begin{cases} 0 & \text{if } x < 0 \\ x & \text{if } x \ge 0 \end{cases}$$

---

## Layer representation in Neural Networks

For a layer $l$ with $m^l$ neurons receiving inputs from layer $l-1$ with $m^{l-1}$ neurons:
* **Weight Matrix notation:** $W_{jk}^l$ represents the weight connecting node $k$ in layer $l-1$ to node $j$ in layer $l$.

```
  Layer (l-1)         Layer (l)           Layer (l+1)
  [a_1^(l-1)] ----\ /----> [a_1^l] ----\ /----> [a_1^(l+1)]
  [a_2^(l-1)] -----X-----> [a_2^l] -----X-----> [a_2^(l+1)]
  ...              X        ...          X        ...
  [a_k^(l-1)] ----/ \----> [a_j^l] ----/ \----> [a_p^(l+1)]
```

* **Layer Equation (Vectorized):**
  $$\vec{z}^l = W^l \vec{a}^{l-1} + \vec{b}^l$$
  $$\vec{a}^l = \sigma(\vec{z}^l)$$

---

## Multi-Layer Forward Pass & Error Propagation

### Network Topology
Consider a network with shape $W^1 \in \mathbb{R}^{3 \times 3}$, $W^2 \in \mathbb{R}^{2 \times 3}$, and $W^3 \in \mathbb{R}^{1 \times 2}$:

```
  Layer 0 (x)      Layer 1 (a^1)      Layer 2 (a^2)      Layer 3 (a^3)
    (a_1^0) --------> (a_1^1) -----
    (a_2^0) --\  /----> (a_2^1) ------X--> (a_1^2) -----
    (a_3^0) ---XX---> (a_3^1) ----/    (a_2^2) ------X--> (a_1^3) -> Cost C
```

* **Forward Pass Recursion:** $\vec{a}^l = \sigma(W^l \vec{a}^{l-1} + \vec{b}^l)$
* **Pre-activation Sums (Linearized Chain):** If we inspect the raw linear combinations without activations:
  $$z_1 = \sum (w_i^1 a^0 + b^1), \quad z_2 = \sum (w_i^2 z_1 + b^2), \quad z_3 = \sum (w_i^3 z_2 + b^3)$$
  $$\frac{\partial z_3}{\partial w_1^1} = \sum \frac{\partial z_3}{\partial z_2} \frac{\partial z_2}{\partial z_1} \frac{\partial z_1}{\partial w_1^1}$$

---

## Advanced Matrix Derivatives & Practical Optimization

### Multi-Layer Nested Expansion
We track the signal propagation sequentially across layers:

```
  x (a^0) --[ W^1, b^1 ]--> z^1 --[ sigma ]--> a^1 --[ W^2, b^2 ]--> z^2 --[ sigma ]--> a^2 --[ W^3, b^3 ]--> z^3 --[ sigma ]--> a^3 ---> Cost C
```

Nested functional mapping for a 3-layer architecture:
$$a^3 = \sigma\left( \begin{bmatrix} w_{11}^3 & w_{12}^3 \end{bmatrix} \sigma\left( \begin{bmatrix} w_{11}^2 & w_{12}^2 & w_{13}^2 \\ w_{21}^2 & w_{22}^2 & w_{23}^2 \end{bmatrix} \vec{a}^1 + \vec{b}^2 \right) + b^3 \right)$$

### Vectorized Weight and Bias Derivatives

For any weight matrix $W^l$ connecting layer $l-1$ to layer $l$:
$$\frac{\partial z_j^l}{\partial w_{jk}^l} = a_k^{l-1}$$

Computing this across all rows $j$ and columns $k$ yields the **outer product** of the error vector and previous activation vector:
$$\frac{\partial C}{\partial W^l} = \vec{\delta}^l (\vec{a}^{l-1})^T = \begin{bmatrix} \delta_1^l \\ \delta_2^l \\ \vdots \\ \delta_j^l \end{bmatrix} \begin{bmatrix} a_1^{l-1} & a_2^{l-1} & \cdots & a_k^{l-1} \end{bmatrix}$$

$$\frac{\partial C}{\partial W^l} = \begin{bmatrix}
\delta_1^l a_1^{l-1} & \delta_1^l a_2^{l-1} & \cdots & \delta_1^l a_k^{l-1} \\
\delta_2^l a_1^{l-1} & \delta_2^l a_2^{l-1} & \cdots & \delta_2^l a_k^{l-1} \\
\vdots & \vdots & \ddots & \vdots \\
\delta_j^l a_1^{l-1} & \delta_j^l a_2^{l-1} & \cdots & \delta_j^l a_k^{l-1}
\end{bmatrix}$$

* **Weight Gradient Shape:** $\frac{\partial C}{\partial W^l}$ matches the dimensions of $W^l$ exactly.
* **Bias Gradient Shape:** $\frac{\partial C}{\partial \vec{b}^l} = \vec{\delta}^l$ matches the dimensions of $\vec{b}^l$.

---

## Jacobians & Neural Networks: Simple Model Analysis

### Mean Squared Error (MSE)
For $m$ training examples with individual error terms $e_i = a^L_i - y_i$:
$$C = \text{MSE} = \frac{1}{m} \sum_{i=1}^{m} (a^L_i - y_i)^2$$

For 3 training examples with an input feature row $\begin{bmatrix} x_1 & x_2 \end{bmatrix}$, the Jacobian of the cost with respect to the weight vector is:
$$J_{C_w} = \frac{1}{3} 
\sum_{i=1}^{3} e_i \begin{bmatrix} x_1 & x_2 \end{bmatrix} = \begin{bmatrix} \frac{\sum e_i}{3} x_1 & \frac{\sum e_i}{3} x_2 \end{bmatrix} = \begin{bmatrix} g_1 & g_2 \end{bmatrix}$$

### ReLU / Gated Branch Derivative View
For the pre-activation input $\vec{w}^T \vec{x} + b$ passed through a ReLU activation, the weight gradient contribution $\frac{\partial C}{\partial \vec{w}}$ is calculated as:
$$\frac{\partial C}{\partial \vec{w}} = \begin{cases} \vec{0} & \text{if } \vec{w}^T \vec{x} + b \le 0 \\ (a - y) \vec{x}^T & \text{if } \vec{w}^T \vec{x} + b > 0 \end{cases}$$

Gradient with respect to individual weights $\vec{w}$:
$$\nabla_{\vec{w}} C = \begin{bmatrix} \frac{\partial C}{\partial w_{11}} \\ \frac{\partial C}{\partial w_{12}} \end{bmatrix}$$

*Note: We transition to vectors and matrices when dealing with high-dimensional structures; single-node paths collapse cleanly to scalar operations.*

---

## The Backpropagation Algorithm (Core Equations)

We propagate error gradients backward using the chain rule to update weights and biases:

1. **Output Layer Error ($\vec{\delta}^L$):**
   $$\vec{\delta}^L = \nabla_{\vec{a}^L} C \odot \sigma'(\vec{z}^L)$$
   
   *Note: Because element-wise activation derivatives form a diagonal matrix, matrix multiplication with $\operatorname{diag}(\sigma'(\vec{z}^L))$ equates to this Hadamard product:*  
   $$\vec{\delta}^L = \operatorname{diag}(\sigma'(\vec{z}^L)) \nabla_{\vec{a}^L} C = \nabla_{\vec{a}^L} C \odot \sigma'(\vec{z}^L)$$

2. **Error Backpropagation to Layer $l$:**
   $$\vec{\delta}^l = \left( (W^{l+1})^T \vec{\delta}^{l+1} \right) \odot \sigma'(\vec{z}^l)$$
3. **Gradient of Cost w.r.t Bias:**
   $$\frac{\partial C}{\partial \vec{b}^l} = \vec{\delta}^l$$
4. **Gradient of Cost w.r.t Weights:**
   $$\frac{\partial C}{\partial W^l} = \vec{\delta}^l (\vec{a}^{l-1})^T$$

*(Where $\odot$ denotes the element-wise Hadamard product)*

---

## Activation Gating & Practical Training Dynamics

### ReLU Gating Profile
For a linear node $z = \vec{w}^T \vec{x} + b$:
* **When $z \le 0$ (Deactivated):** The gradient contribution is gated off completely: $\vec{0}$.
* **When $z > 0$ (Activated):** The gradient passes through scaled directly by the active input vector $\vec{x}$.

### Mini-Batch Gradient Descent (SGD)
Instead of updating parameters on a single noisy sample or processing the entire dataset $m$ simultaneously, we use mini-batches to optimize throughput and convergence stability.

*Example:* For $m = 1,000,000$ and a batch size of $120$:
$$\text{Steps per Epoch} = \frac{1,000,000}{120} \approx 8,334 \text{ updates}$$
This reduces gradient variance while remaining highly computationally efficient.

---

## Training Loop Flow & Parameter Updates

```
  [Forward Pass] --> Store all z^l and a^l --> Compute Cost C
         ^                                           |
         |                                           v
  Update W^l, b^l <---- Compute dC/dW^l, dC/db^l < [Backward Pass: delta^L -> ... -> delta^1]
```

### Unified Parameter Update
We flatten (unroll) all weight matrices and bias vectors into a single parameter vector $\Theta$ to perform the gradient descent step:

$$\Theta \leftarrow \Theta - \alpha \nabla_{\Theta} C$$

Which equates to:
$$W^l \leftarrow W^l - \alpha \frac{\partial C}{\partial W^l}$$
$$\vec{b}^l \leftarrow \vec{b}^l - \alpha \frac{\partial C}{\partial \vec{b}^l}$$

```
  Compute dC/dW^l, dC/db^l (Backprop)
                 |
                 v
  W^l  <---  W^l - alpha * (dC/dW^l)
  b^l  <---  b^l - alpha * (dC/db^l)
```