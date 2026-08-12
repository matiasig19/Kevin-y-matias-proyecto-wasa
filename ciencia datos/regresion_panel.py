import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import numpy as np
import tkinter as tk
from tkinter import messagebox

# === INTERFAZ GRÁFICA ===
def ejecutar_modelo():
    try:
        # Obtener los datos desde los cuadros de texto
        fechas_texto = entry_fechas.get("1.0", tk.END).strip().split("\n")
        co2_texto = entry_co2.get("1.0", tk.END).strip().split("\n")

        if len(fechas_texto) != len(co2_texto):
            messagebox.showerror("Error", "Debe haber la misma cantidad de fechas y valores CO₂.")
            return

        # Crear el DataFrame
        df = pd.DataFrame({
            "fecha": pd.to_datetime(fechas_texto, errors="coerce"),
            "CO2": pd.to_numeric(co2_texto, errors="coerce")
        }).dropna().sort_values("fecha").reset_index(drop=True)

        if df.shape[0] < 2:
            messagebox.showerror("Error", "Se necesitan al menos 2 datos válidos.")
            return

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

        # === PREDICCIÓN FUTURA (30 DÍAS) ===
        futuro = pd.date_range(start=df["fecha"].max(), periods=30, freq="D")
        X_future = ((futuro.astype("int64") // 10**9).to_numpy()).reshape(-1, 1)
        y_future = modelo.predict(X_future)

        # === GRÁFICO ===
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

        # === RESULTADOS ===
        print("Pendiente (ppm/día):", modelo.coef_[0] * 86400)
        print("Intersección:", modelo.intercept_)
        print("R²:", modelo.score(X, y))

        # Guardar predicciones
        predicciones = pd.DataFrame({"Fecha": futuro, "CO2_Predicho": y_future})
        predicciones.to_csv("predicciones_CO2_futuras.csv", index=False)
        messagebox.showinfo("Éxito", "Predicciones guardadas en 'predicciones_CO2_futuras.csv'.")

    except Exception as e:
        messagebox.showerror("Error inesperado", str(e))

# === CREAR VENTANA PRINCIPAL ===
ventana = tk.Tk()
ventana.title("Predicción de CO₂ con regresión lineal")
ventana.geometry("600x450")

tk.Label(ventana, text="Fechas (YYYY-MM-DD, una por línea):", font=("Arial", 10, "bold")).pack(pady=5)
entry_fechas = tk.Text(ventana, height=8, width=40)
entry_fechas.pack()

tk.Label(ventana, text="Valores de CO₂ (ppm, uno por línea):", font=("Arial", 10, "bold")).pack(pady=5)
entry_co2 = tk.Text(ventana, height=8, width=40)
entry_co2.pack()

tk.Button(ventana, text="Ejecutar modelo", command=ejecutar_modelo, bg="#0078FF", fg="white", font=("Arial", 11, "bold")).pack(pady=15)

ventana.mainloop()
