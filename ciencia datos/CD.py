import pandas as pd
import matplotlib.pyplot as plt



# DataFrame sencillo
data = {
    "Nombre": ["Ana", "Luis", "Carlos"],
    "Edad": [23, 30, 27],
    "Ciudad": ["Bogotá", "Medellín", "Cali"]
}

df = pd.DataFrame(data)
df.shape[1]
print()
print(df)
print()