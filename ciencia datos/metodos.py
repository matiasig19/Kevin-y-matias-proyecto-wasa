# ============================
# 📌 Pandas Cheat Sheet (básico)
# ============================

# --- Exploración de datos ---
# df.head(n)         -> Primeras n filas
# df.tail(n)         -> Últimas n filas
# df.info()          -> Info columnas, tipos y nulos
# df.describe()      -> Estadísticas básicas
# df.shape           -> (filas, columnas)

# --- Selección ---
# df['col']          -> Una columna
# df[['c1','c2']]    -> Varias columnas
# df.iloc[fila, col] -> Selección por índice
# df.loc[fila, col]  -> Selección por nombre
# df.query("edad>30")-> Filtrado con condición

# --- Orden y filtrado ---
# df.sort_values(by='col', ascending=False) -> Ordenar
# df[df['col']>valor] -> Filtrar filas
# df.dropna()         -> Eliminar nulos
# df.fillna(valor)    -> Rellenar nulos

# --- Estadísticas ---
# df.mean()          -> Media
# df.sum()           -> Suma
# df.max(), df.min() -> Máx y mín
# df['col'].value_counts() -> Frecuencia valores
# df.groupby('col').mean() -> Agrupar y calcular media

# --- Manipulación ---
# df.drop('col', axis=1) -> Eliminar columna
# df.rename(columns={'old':'new'}) -> Renombrar columna
# df.apply(funcion)      -> Aplicar función
# df.merge(df2, on='col')-> Unir DataFrames (JOIN)
# pd.concat([df1,df2])   -> Concatenar DataFrames
