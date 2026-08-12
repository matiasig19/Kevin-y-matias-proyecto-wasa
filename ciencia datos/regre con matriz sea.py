import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import numpy as np
import seaborn as sns  


df = pd.read_csv("datos.csv", parse_dates=["fecha"])


for col in df.columns:
    if col != "fecha":
        df[col] = pd.to_numeric(df[col], errors="coerce")


df = df.dropna().sort_values("fecha").reset_index(drop=True)

if df.shape[0] < 2:
    raise ValueError("No hay suficientes datos válidos después de limpiar NaNs.")



df["ts"] = df["fecha"].view("int64") // 10**9
X = df["ts"].values.reshape(-1, 1)
y = df["CO2"].values

modelo = LinearRegression()
modelo.fit(X, y)

X_range = np.linspace(X.min(), X.max(), 200).reshape(-1, 1)
y_range = modelo.predict(X_range)
dates_range = pd.to_datetime(X_range.flatten(), unit="s")


plt.figure(figsize=(12, 6))
plt.scatter(df["fecha"], df["CO2"], label="Datos CO2", alpha=0.7, color="#1f77b4", zorder=2)
plt.plot(dates_range, y_range, linewidth=2.5, label="Regresión lineal", color="#d62728", zorder=3)
plt.xlabel("Fecha", fontsize=12)
plt.ylabel("CO₂ (ppm)", fontsize=12)
plt.title("Evolución del CO₂ con regresión lineal", fontsize=14, fontweight="bold")
plt.legend()
plt.grid(True, linestyle="--", color="#7f7f7f", alpha=0.5)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

print("Pendiente (ppm por segundo):", modelo.coef_[0])
print("Pendiente (ppm por día):", modelo.coef_[0] * 86400)
print("Intersección (ppm):", modelo.intercept_)
print("R²:", modelo.score(X, y))


plt.figure(figsize=(10, 6))
corr = df.drop(columns=["fecha", "ts"]).corr()  
sns.heatmap(corr, annot=True, cmap="coolwarm", center=0, fmt=".2f", linewidths=0.5)
plt.title("Matriz de correlación entre variables", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.show()
