import pandas as pd

df = pd.read_parquet("nifty_89_features.parquet")

markov_cols = [
    "f_0","f_1","f_71","f_72",
    "f_73","f_74","f_75","f_76"
]

print(
    df[markov_cols]
    .agg(["mean","std","min","max"])
    .T
)

markov_cols = ["f_0","f_1","f_71","f_72","f_73","f_74","f_75","f_76"]

print(df[markov_cols].corr())