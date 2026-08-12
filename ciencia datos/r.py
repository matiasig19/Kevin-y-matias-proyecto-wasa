import pandas as pd


df = pd.DataFrame()
df['color'] = ['blue','red','yellow','green',"azul"]
df['radius'] = [2,4,3,5,7]
df['diameter'] = df['radius'] * 2
print(df)