import polars as pl

df = pl.read_json("bash-commands-dataset/dataset.json")

print(df.head())


