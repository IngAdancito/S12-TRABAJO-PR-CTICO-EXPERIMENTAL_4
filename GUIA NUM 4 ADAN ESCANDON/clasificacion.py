from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
import numpy as np

iris = load_iris()
X, y = iris.data, iris.target


print("Nombres de las clases:", iris.target_names)
print("Forma de los datos (muestras, caracteristicas):", X.shape)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

model = KNeighborsClassifier(n_neighbors=3)
model.fit(X_train, y_train) 

y_pred = model.predict(X_test)
print("\n--- Evaluación ---")
print("Exactitud del modelo:", accuracy_score(y_test, y_pred))

nueva_flor = np.array([[5.1, 3.5, 1.4, 0.2]])

pred_indice = model.predict(nueva_flor)[0]

nombre_predicho = iris.target_names[pred_indice]

print("\n--- Predicción de Nueva Flor ---")
print("Características de la flor nueva:", nueva_flor[0])
print("Clase predicha (índice):", pred_indice)
print("Nombre de la clase predicha:", nombre_predicho)