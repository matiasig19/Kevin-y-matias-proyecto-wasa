import matplotlib.pyplot as plt

# Datos extraídos del contenido de la tabla/entrevistas
problemas = {
    "Plagas": 2,
    "Aire contaminado": 4,
    "Falta de información": 2,
    "Mal estado de vías": 1,
    "Necesidad de regulación": 1,
}

soluciones = {
    "CanSat": 3,
    "Sensores fijos/móviles (red escolar)": 2,
    "Bioinsecticidas": 1,
    "Dispositivo autónomo terrestre": 1,
    "Capacitación/comunidad": 1,
}

# Crear figura con dos gráficos
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Gráfico 1: Problemas
axes[0].bar(problemas.keys(), problemas.values(), color="skyblue")
axes[0].set_title("Problemas más mencionados en entrevistas")
axes[0].set_ylabel("Frecuencia")
axes[0].tick_params(axis='x', rotation=30)

# Gráfico 2: Soluciones
axes[1].pie(soluciones.values(), labels=soluciones.keys(), autopct='%1.1f%%', startangle=90)
axes[1].set_title("Distribución de soluciones propuestas")

plt.tight_layout()
plt.show()
