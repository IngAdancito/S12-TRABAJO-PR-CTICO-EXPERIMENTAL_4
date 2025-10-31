import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
import numpy as np

X = np.array([[0,0], [0,1], [1,0], [1,1]], dtype='float32') 
y = np.array([[0], [1], [1], [0]], dtype='float32')       

model = Sequential([

    Dense(4, activation='relu', input_shape=(2,)), 
    
    Dense(1, activation='sigmoid') 
])

model.compile(optimizer='adam', 
              loss='binary_crossentropy', 
              metrics=['accuracy'])


print("Iniciando entrenamiento...")
model.fit(X, y, epochs=500, verbose=0)
print("Entrenamiento finalizado.")


print("\n--- Evaluación de Predicciones ---")
print("Entradas (X):")
print(X)


predicciones_prob = model.predict(X)
predicciones_finales = predicciones_prob.round()

print("\nPredicciones XOR (probabilidad):")
print(predicciones_prob)

print("\nPredicciones XOR (redondeadas a 0 o 1):")
print(predicciones_finales)

loss, accuracy = model.evaluate(X, y, verbose=0)
print(f"\nPrecisión final del modelo: {accuracy*100:.2f}%")