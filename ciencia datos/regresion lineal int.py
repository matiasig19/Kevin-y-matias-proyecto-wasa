import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import numpy as np

# === CARGA Y LIMPIEZA ===
df = pd.read_csv("datos.csv", parse_dates=["fecha"])
df["CO2"] = pd.to_numeric(df["CO2"], errors="coerce")
df = df.dropna(subset=["fecha", "CO2"]).sort_values("fecha").reset_index(drop=True)

if df.shape[0] < 2:
    raise ValueError("No hay suficientes datos válidos después de limpiar NaNs.")

# === CONVERSIÓN TEMPORAL ===
df["ts"] = df["fecha"].astype("int64") // 10**9

# === REGRESIÓN LINEAL ===
X = df["ts"].values.reshape(-1, 1)
y = df["CO2"].values

modelo = LinearRegression()
modelo.fit(X, y)

# === PREDICCIÓN Y RANGO DE DATOS ===
X_range = np.linspace(X.min(), X.max(), 200).reshape(-1, 1)
y_range = modelo.predict(X_range)
dates_range = pd.to_datetime(X_range.flatten(), unit="s")

# === GRÁFICO DE REGRESIÓN ===
plt.figure(figsize=(12, 6))
plt.scatter(df["fecha"], df["CO2"], label="Datos CO₂", alpha=0.7, color="#0000ff", zorder=2)
plt.plot(dates_range, y_range, linewidth=2.5, label="Regresión lineal", color="#FC0101", zorder=3)
plt.xlabel("Fecha", fontsize=12)
plt.ylabel("CO₂ (ppm)", fontsize=12)
plt.title("Evolución del CO₂ con regresión lineal", fontsize=14, fontweight="bold")
plt.legend()
plt.grid(True, alpha=0.3)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# === RESULTADOS ===
print("Pendiente (ppm por segundo):", modelo.coef_[0])
print("Pendiente (ppm por día):", modelo.coef_[0] * 86400)
print("Intersección (ppm):", modelo.intercept_)
print("R²:", modelo.score(X, y))

# === MATRIZ DE CORRELACIÓN ===
corr = df.drop(columns=["fecha", "ts"]).corr()

plt.figure(figsize=(10, 6))
im = plt.imshow(corr, cmap="coolwarm", interpolation="nearest")
plt.colorbar(im, fraction=0.046, pad=0.04)
plt.xticks(range(len(corr.columns)), corr.columns, rotation=45, ha="right")
plt.yticks(range(len(corr.columns)), corr.columns)
plt.title("Matriz de correlación entre variables", fontsize=14, fontweight="bold")

for i in range(len(corr.columns)):
    for j in range(len(corr.columns)):
        plt.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", color="black")

plt.tight_layout()
plt.show()

# === PREDICCIÓN FUTURA (30 DÍAS) ===
futuro = pd.date_range(start=df["fecha"].max(), periods=30, freq="D")
X_future = ((futuro.astype("int64") // 10**9).to_numpy()).reshape(-1, 1)

y_future = modelo.predict(X_future)

# === GRÁFICO CON PREDICCIÓN ===
plt.figure(figsize=(12, 6))
plt.scatter(df["fecha"], y, label="Datos CO₂", color="#00FFFF", alpha=0.7)
plt.plot(dates_range, y_range, label="Regresión lineal", color="#ff0000", linewidth=2)
plt.plot(futuro, y_future, "o--", color="#88ff00", label="Predicción futura")
plt.xlabel("Fecha")
plt.ylabel("CO₂ (ppm)")
plt.title("Evolución y predicción futura del CO₂")
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# === MOSTRAR Y GUARDAR PREDICCIONES ===
predicciones = pd.DataFrame({"Fecha": futuro, "CO2_Predicho": y_future})
print("\n=== Predicciones futuras (30 días) ===")
print(predicciones.head(15))

predicciones.to_csv("predicciones_CO2_futuras.csv", index=False)
print("\nArchivo 'predicciones_CO2_futuras.csv' guardado.")
