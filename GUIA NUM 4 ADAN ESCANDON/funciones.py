import numpy as np
import matplotlib.pyplot as plt

#funciones de activación
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def tanh(x):
    return np.tanh(x)

def relu(x):
    return np.maximum(0, x)

def leaky_relu(x, alpha=0.1):
    return np.where(x > 0, x, alpha * x)

#rango
x = np.linspace(-5, 5, 100)

#subgráficos
fig, axes = plt.subplots(2, 2, figsize=(12, 12))
axes = axes.flatten()
fig.delaxes(axes[-1])

functions = [
    (sigmoid, "Función Sigmoide"),
    (tanh, "Tangente Hiperbólica (Tanh)"),
    (relu, "ReLU ($\max(0, x)$)"),
    (leaky_relu, "Leaky ReLU ($\\alpha=0.1$)")
]

for i, (func, title) in enumerate(functions):
    y = func(x)
    ax = axes[i]
    ax.plot(x, y)
    ax.set_title(title, fontsize=14)
    ax.grid(True)
    ax.axhline(0, color='black', linewidth=0.5)
    ax.axvline(0, color='black', linewidth=0.5)
    ax.set_xlabel('Entrada (x)', fontsize=10)
    ax.set_ylabel('Salida f(x)', fontsize=10)

plt.tight_layout()
plt.savefig('funciones_activacion_comparacion.png')
print("funciones_activacion_comparacion.png")
