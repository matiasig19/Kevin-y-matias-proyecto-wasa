
import matplotlib.pyplot as plt
import pandas as pd

# Carga
df = pd.read_csv("aves.csv")
#media
mean_value = df['neck_vertebrae'].mean()
print(f"Media de vértebras: {mean_value}")
# Gráfico de barras: especie vs número de vértebras
plt.bar(df['species'], df['neck_vertebrae'])
# Línea horizontal para la media
plt.axhline(mean_value, color='black', linestyle='--', label=f'Media = {mean_value:.2f}')
# Etiquetas


plt.xlabel('Especie')
plt.ylabel('Número de vértebras cervicales')
plt.title('Vértebras cervicales en diferentes aves')

# Rotar etiquetas del eje X para que se lean
plt.xticks(rotation=90)


plt.show()
