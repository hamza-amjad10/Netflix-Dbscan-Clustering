import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler,MinMaxScaler,OneHotEncoder,LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score
from sklearn.metrics import silhouette_samples


pd.set_option("display.max_columns",None)
pd.set_option("display.width",None)

df=pd.read_csv("netflix_titles.csv")


df.drop(["show_id","title","description","cast","director"],axis=1,inplace=True)


# print(df.info())
# print(df.isnull().sum())
# print(df["release_year"].skew())
X=df[["type","country","date_added","release_year","rating","duration","listed_in"]]


cate_columns_fill=["country","date_added","duration","rating"]
numeric_columns=["release_year"]

cate_column=["type","listed_in"]

fill_cate=Pipeline([
    ("cate columns",SimpleImputer(strategy="most_frequent")),
     ("cat_encoding",OneHotEncoder(drop="first",sparse_output=False))
])

cate_encoding=Pipeline([
    ("cat_encoding",OneHotEncoder(drop="first",sparse_output=False))
])

fill_numeric=Pipeline([
    ("numeric columns",StandardScaler())  
])


preprocessing=ColumnTransformer([
    ("cat_columns_fil",fill_cate,cate_columns_fill),
    ("cate_coluns_encode",cate_encoding,cate_column),
    ("numeric_columns",fill_numeric,numeric_columns)
])


# pipeline=Pipeline([
#     ("all_columns",preprocessing),
#     ("model",DBSCAN(eps=2,min_samples=3))
# ])


eps_values = [0.5, 1, 2, 3, 5]
min_samples = [3, 5, 10]

X_preprocessed = preprocessing.fit_transform(X)

for eps in eps_values:
    for ms in min_samples:
        model = DBSCAN(eps=eps, min_samples=ms)
        labels = model.fit_predict(X_preprocessed)
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise = list(labels).count(-1)
        print(f"eps={eps}, min_samples={ms} → clusters={n_clusters}, noise={n_noise}")


