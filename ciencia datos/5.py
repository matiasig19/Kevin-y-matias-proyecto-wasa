
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import numpy as np

# Leer datos
df = pd.read_csv("aves.csv")

# Variable independiente: índice
X = np.array(range(len(df))).reshape(-1, 1)

# Variable dependiente (ajusta el nombre de la columna)
y = df["neck_vertebrae"]

# Crear y entrenar el modelo
modelo = LinearRegression()
modelo.fit(X, y)

# Predicción
y_pred = modelo.predict(X)

# Gráfico
plt.figure(figsize=(12, 6))
plt.scatter(X, y, color="blue", label="Datos")
plt.plot(X, y_pred, color="red", label="Regresión lineal")
plt.xlabel("Índice de especie")
plt.ylabel("Número de vértebras cervicales")
plt.title("Regresión lineal")
plt.legend()

# Etiquetas en eje X
plt.xticks(X.flatten(), df["species"], rotation=90)

# Ajustar diseño y mostrar
plt.tight_layout()
plt.show()
