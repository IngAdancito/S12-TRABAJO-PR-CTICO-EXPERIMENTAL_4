import matplotlib.pyplot as plt
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers


x_train = np.array([[0,0],[0,1],[1,0],[1,1]], dtype= "float32")
y_train = np.array([[0],[1],[1],[0]], dtype= "float32")


model = keras.Sequential()
model.add(layers.Dense(2, input_dim = 2, activation= 'relu'))
model.add(layers.Dense(1, activation = 'sigmoid'))

model.compile(
    optimizer = keras.optimizers.Adam(0.1), 
    loss= 'mean_squared_error',           
    metrics= ['accuracy']                 
)

fit_history = model.fit(x_train, y_train, epochs =50, batch_size=4, verbose=0) 

loss_curve = fit_history.history['loss']

plt.plot(loss_curve,label='Pérdida')
plt.legend(loc='lower left')
plt.title('Resultado del Entrenamiento (Puerta XOR)')
plt.xlabel('Época')
plt.ylabel('Pérdida (MSE)')
plt.show()


weights_HL, biases_HL = model.layers[0].get_weights()
weights_OL, biases_OL = model.layers[1].get_weights()

print("\n--- Pesos y Sesgos Aprendidos ---")
print("Pesos de la Capa Oculta:\n", weights_HL)
print("Sesgos de la Capa Oculta:\n", biases_HL)
print("Pesos de la Capa de Salida:\n", weights_OL)
print("Sesgos de la Capa de Salida:\n", biases_OL)

prediccion = model.predict(x_train)
print("\n--- Predicciones del Modelo ---")
print("Entradas (X_train):\n", x_train)
print("Salidas Esperadas (Y_train):\n", y_train)
print("Predicciones (salida Sigmoide - probabilidad):\n", prediccion)
print("Predicciones redondeadas (0 o 1):\n", prediccion.round())