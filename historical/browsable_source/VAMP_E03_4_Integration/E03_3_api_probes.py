import json
import warnings
import numpy as np
import pandas as pd
import sklearn
import pydantic

from sklearn.cluster import KMeans
from sklearn.ensemble import AdaBoostClassifier
from sklearn.ensemble import BaggingClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LinearRegression
from pydantic import BaseModel, Field

X = [[0], [1], [2], [3]]
y = [0, 0, 1, 1]

class Sample(BaseModel):
    value: int

tests = [
    ("pandas", "series_append",
     lambda: pd.Series([1]).append(pd.Series([2]))),
    ("pandas", "dataframe_append",
     lambda: pd.DataFrame({"x":[1]}).append(
         pd.DataFrame({"x":[2]}))),
    ("pandas", "series_iteritems",
     lambda: list(pd.Series([1,2]).iteritems())),
    ("pandas", "dataframe_iteritems",
     lambda: list(pd.DataFrame({"x":[1]}).iteritems())),
    ("pandas", "dataframe_lookup",
     lambda: pd.DataFrame({"x":[1]}).lookup([0],["x"])),
    ("pandas", "concat_control",
     lambda: pd.concat([pd.Series([1]),pd.Series([2])])),
    ("pandas", "groupby_control",
     lambda: pd.DataFrame({"g":[1,1],"x":[2,3]})
               .groupby("g")["x"].sum()),
    ("pandas", "merge_control",
     lambda: pd.merge(pd.DataFrame({"x":[1]}),
                      pd.DataFrame({"x":[1]}),on="x")),

    ("sklearn", "kmeans_full",
     lambda: KMeans(n_clusters=2,algorithm="full",
                    n_init=10,random_state=42).fit(X)),
    ("sklearn", "kmeans_auto",
     lambda: KMeans(n_clusters=2,algorithm="auto",
                    n_init=10,random_state=42).fit(X)),
    ("sklearn", "adaboost_base_estimator",
     lambda: AdaBoostClassifier(
         base_estimator=DecisionTreeClassifier(),
         random_state=42).fit(X,y)),
    ("sklearn", "bagging_base_estimator",
     lambda: BaggingClassifier(
         base_estimator=DecisionTreeClassifier(),
         random_state=42).fit(X,y)),
    ("sklearn", "onehot_sparse",
     lambda: OneHotEncoder(sparse=False).fit_transform(X)),
    ("sklearn", "linear_normalize",
     lambda: LinearRegression(normalize=True).fit(X,y)),
    ("sklearn", "kmeans_control",
     lambda: KMeans(n_clusters=2,n_init=10,
                    random_state=42).fit(X)),
    ("sklearn", "tree_control",
     lambda: DecisionTreeClassifier(
         random_state=42).fit(X,y)),
    ("sklearn", "forest_control",
     lambda: RandomForestClassifier(
         n_estimators=10,random_state=42).fit(X,y)),

    ("pydantic", "parse_obj",
     lambda: Sample.parse_obj({"value":1})),
    ("pydantic", "dict_method",
     lambda: Sample(value=1).dict()),
    ("pydantic", "field_const",
     lambda: Field(1,const=True)),
    ("pydantic", "field_regex",
     lambda: Field(...,regex="^[a-z]+$")),
    ("pydantic", "model_creation_control",
     lambda: Sample(value=1)),
    ("pydantic", "type_conversion_control",
     lambda: Sample(value="2").value),
    ("pydantic", "schema_control",
     lambda: Sample.schema())
]

results = []

for repo, claim, probe in tests:
    record = {"repository":repo,"claim":claim}

    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")

        try:
            value = probe()
            record.update(
                status="VALID",
                result=str(value)[:1000]
            )
        except Exception as exc:
            record.update(
                status="EXCEPTION",
                error_type=type(exc).__name__,
                error=str(exc)
            )

        record["warnings"] = [
            str(w.message) for w in ws
        ]

    results.append(record)

print(json.dumps({
    "versions":{
        "numpy":np.__version__,
        "pandas":pd.__version__,
        "sklearn":sklearn.__version__,
        "pydantic":pydantic.__version__
    },
    "results":results
},indent=2))
