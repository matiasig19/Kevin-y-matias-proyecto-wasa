import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np
import seaborn as sns

# Cargar datos
df = pd.read_csv("datos.csv", parse_dates=["fecha"])

# Limpiar datos - convertir todas las columnas numéricas
numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
for col in df.columns:
    if col != "fecha":
        df[col] = pd.to_numeric(df[col], errors="coerce")

# Eliminar filas con valores nulos
df = df.dropna().sort_values("fecha").reset_index(drop=True)

if df.shape[0] < 2:
    raise ValueError("No hay suficientes datos válidos después de limpiar NaNs.")

# Crear variables temporales adicionales
df["ts"] = df["fecha"].view("int64") // 10**9
df["año"] = df["fecha"].dt.year
df["mes"] = df["fecha"].dt.month
df["dia_año"] = df["fecha"].dt.dayofyear
df["trimestre"] = df["fecha"].dt.quarter

# Variables estacionales (ciclicas)
df["sin_mes"] = np.sin(2 * np.pi * df["mes"] / 12)
df["cos_mes"] = np.cos(2 * np.pi * df["mes"] / 12)
df["sin_dia"] = np.sin(2 * np.pi * df["dia_año"] / 365)
df["cos_dia"] = np.cos(2 * np.pi * df["dia_año"] / 365)

print("=== Información del dataset ===")
print(f"Dimensiones: {df.shape}")
print(f"Columnas disponibles: {list(df.columns)}")
print(f"Rango de fechas: {df['fecha'].min()} a {df['fecha'].max()}")

# Identificar variables predictoras (excluir CO2, fecha y variables derivadas de fecha básicas)
exclude_cols = ["CO2", "fecha", "ts", "año", "mes", "dia_año", "trimestre"]
available_predictors = [col for col in df.columns if col not in exclude_cols]

print(f"\nVariables predictoras disponibles: {available_predictors}")

# Seleccionar variables para el modelo multivariado
# Incluimos tiempo + variables cíclicas + otras variables disponibles
predictor_vars = ["ts", "sin_mes", "cos_mes", "sin_dia", "cos_dia"] + available_predictors

# Verificar que las variables existen
predictor_vars = [var for var in predictor_vars if var in df.columns]
print(f"Variables finales para el modelo: {predictor_vars}")

# Preparar datos para regresión múltiple
X_multi = df[predictor_vars].values
y = df["CO2"].values

# Estandarizar las variables predictoras
scaler = StandardScaler()
X_multi_scaled = scaler.fit_transform(X_multi)

# Modelo de regresión múltiple
modelo_multi = LinearRegression()
modelo_multi.fit(X_multi_scaled, y)

# Predicciones
y_pred_multi = modelo_multi.predict(X_multi_scaled)

# Modelo simple para comparación
X_simple = df["ts"].values.reshape(-1, 1)
modelo_simple = LinearRegression()
modelo_simple.fit(X_simple, y)
y_pred_simple = modelo_simple.predict(X_simple)

# Métricas de comparación
r2_multi = r2_score(y, y_pred_multi)
r2_simple = r2_score(y, y_pred_simple)
rmse_multi = np.sqrt(mean_squared_error(y, y_pred_multi))
rmse_simple = np.sqrt(mean_squared_error(y, y_pred_simple))

print("\n=== Comparación de modelos ===")
print(f"Modelo Simple  - R²: {r2_simple:.4f}, RMSE: {rmse_simple:.4f}")
print(f"Modelo Múltiple - R²: {r2_multi:.4f}, RMSE: {rmse_multi:.4f}")
print(f"Mejora en R²: {((r2_multi - r2_simple) / r2_simple * 100):.2f}%")

# Importancia de variables
feature_importance = pd.DataFrame({
    'Variable': predictor_vars,
    'Coeficiente': modelo_multi.coef_,
    'Importancia_Abs': np.abs(modelo_multi.coef_)
}).sort_values('Importancia_Abs', ascending=False)

print(f"\n=== Importancia de variables ===")
print(feature_importance)

# Visualizaciones

# 1. Comparación de predicciones
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.scatter(df["fecha"], y, label="Datos reales", alpha=0.7, color="#1f77b4", s=30)
plt.plot(df["fecha"], y_pred_simple, label=f"Modelo simple (R²={r2_simple:.3f})", 
         color="#d62728", linewidth=2)
plt.plot(df["fecha"], y_pred_multi, label=f"Modelo múltiple (R²={r2_multi:.3f})", 
         color="#ff7f0e", linewidth=2)
plt.xlabel("Fecha")
plt.ylabel("CO₂ (ppm)")
plt.title("Comparación de modelos")
plt.legend()
plt.xticks(rotation=45)

# 2. Residuos
plt.subplot(1, 3, 2)
residuos_multi = y - y_pred_multi
plt.scatter(y_pred_multi, residuos_multi, alpha=0.6, color="#2ca02c")
plt.axhline(y=0, color='red', linestyle='--')
plt.xlabel("Predicciones")
plt.ylabel("Residuos")
plt.title("Residuos del modelo múltiple")

# 3. Importancia de variables
plt.subplot(1, 3, 3)
top_features = feature_importance.head(8)  # Top 8 variables
plt.barh(range(len(top_features)), top_features['Importancia_Abs'], color="#9467bd")
plt.yticks(range(len(top_features)), top_features['Variable'])
plt.xlabel("Importancia absoluta")
plt.title("Importancia de variables")

plt.tight_layout()
plt.show()

# Matriz de correlación (solo variables numéricas)
numeric_vars = df.select_dtypes(include=[np.number]).columns
if len(numeric_vars) > 1:
    plt.figure(figsize=(12, 8))
    correlation_matrix = df[numeric_vars].corr()
    
    # Usar seaborn para una mejor visualización
    mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
    sns.heatmap(correlation_matrix, mask=mask, annot=True, cmap='coolwarm', 
                center=0, square=True, fmt='.2f')
    plt.title("Matriz de correlación entre variables")
    plt.tight_layout()
    plt.show()

# Predicciones futuras
futuro = pd.date_range(start=df["fecha"].max() + pd.Timedelta(days=1), periods=30, freq="D")

# Crear dataframe para futuro con todas las variables necesarias
df_futuro = pd.DataFrame({"fecha": futuro})
df_futuro["ts"] = df_futuro["fecha"].view("int64") // 10**9
df_futuro["año"] = df_futuro["fecha"].dt.year
df_futuro["mes"] = df_futuro["fecha"].dt.month
df_futuro["dia_año"] = df_futuro["fecha"].dt.dayofyear
df_futuro["trimestre"] = df_futuro["fecha"].dt.quarter
df_futuro["sin_mes"] = np.sin(2 * np.pi * df_futuro["mes"] / 12)
df_futuro["cos_mes"] = np.cos(2 * np.pi * df_futuro["mes"] / 12)
df_futuro["sin_dia"] = np.sin(2 * np.pi * df_futuro["dia_año"] / 365)
df_futuro["cos_dia"] = np.cos(2 * np.pi * df_futuro["dia_año"] / 365)

# Para variables adicionales, usar la media de los últimos valores
for var in available_predictors:
    if var in df.columns:
        df_futuro[var] = df[var].tail(10).mean()  # Promedio de últimos 10 valores

# Preparar datos futuros para predicción
X_futuro = df_futuro[predictor_vars].values
X_futuro_scaled = scaler.transform(X_futuro)
y_futuro_multi = modelo_multi.predict(X_futuro_scaled)

# Predicciones simples para comparación
X_futuro_simple = df_futuro["ts"].values.reshape(-1, 1)
y_futuro_simple = modelo_simple.predict(X_futuro_simple)

# Gráfico de predicciones futuras
plt.figure(figsize=(14, 6))

# Datos históricos
plt.scatter(df["fecha"], y, label="Datos históricos", alpha=0.6, color="#1f77b4", s=25)

# Predicciones históricas
plt.plot(df["fecha"], y_pred_multi, label="Ajuste múltiple", color="#ff7f0e", linewidth=2)

# Predicciones futuras
plt.plot(futuro, y_futuro_simple, "o--", color="#d62728", 
         label="Predicción simple", markersize=4)
plt.plot(futuro, y_futuro_multi, "s--", color="#2ca02c", 
         label="Predicción múltiple", markersize=4)

plt.axvline(x=df["fecha"].max(), color='gray', linestyle=':', alpha=0.7, 
            label="Inicio predicción")

plt.xlabel("Fecha")
plt.ylabel("CO₂ (ppm)")
plt.title("Evolución y predicción futura del CO₂ (Modelo Múltiple)")
plt.legend()
plt.xticks(rotation=45)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# Tabla de predicciones
predicciones_comparacion = pd.DataFrame({
    "Fecha": futuro,
    "CO2_Simple": y_futuro_simple,
    "CO2_Multiple": y_futuro_multi,
    "Diferencia": y_futuro_multi - y_futuro_simple
})

print("\n=== Predicciones futuras (30 días) - Comparación ===")
print(predicciones_comparacion.head(15))

print(f"\nDiferencia promedio entre modelos: {predicciones_comparacion['Diferencia'].mean():.3f} ppm")
print(f"Desviación estándar de diferencias: {predicciones_comparacion['Diferencia'].std():.3f} ppm")