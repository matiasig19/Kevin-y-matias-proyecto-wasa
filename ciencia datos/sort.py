import pandas as pd

# DataFrame de ejemplo
df = pd.read_csv("aves.csv")

print("Antes de ordenar:")
print(df)

# Ordenar descendente
ordenado = df.sort_values(by="neck_vertebrae", ascending=False)

print("\nDespués de ordenar:")
print(ordenado)
