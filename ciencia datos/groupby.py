import pandas as pd

data = {
    "Ciudad": ["Bogotá", "Bogotá", "Cali", "Cali", "Medellín"],
    "Ventas": [100, 200, 150, 120, 300],
    "Vendedor": ["Ana", "Luis", "Carlos", "Laura", "Pedro"]
}

df = pd.DataFrame(data)

# Agrupar por ciudad y sumar ventas
print(df.groupby("Ciudad")["Ventas"].sum())
