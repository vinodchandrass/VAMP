import json
import sys
import numpy as np

results = []

def check(name, test):
    try:
        assert bool(test()), "Behavioural assertion failed"
        results.append({"claim": name, "status": "PASS"})
    except Exception as exc:
        results.append({
            "claim": name,
            "status": "FAIL",
            "error": str(exc)
        })

if sys.argv[1] == "numpy":

    check("msort", lambda:
          np.array_equal(
              np.sort([[3,1],[2,4]], axis=0),
              [[2,1],[3,4]]))

    check("float_alias", lambda:
          np.float64(1.5) == 1.5)

    check("complex_alias", lambda:
          np.complex128(1+2j) == 1+2j)

    check("string_alias", lambda:
          np.bytes_("VAMP") == b"VAMP")

else:
    import pandas as pd
    from sklearn.cluster import KMeans
    from sklearn.ensemble import (
        AdaBoostClassifier, BaggingClassifier
    )
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.preprocessing import (
        OneHotEncoder, StandardScaler
    )
    from sklearn.linear_model import LinearRegression
    from sklearn.pipeline import make_pipeline
    from pydantic import BaseModel, Field, ValidationError
    from typing import Literal

    X = [[0], [1], [2], [3]]
    y = [0, 0, 1, 1]

    check("series_append", lambda:
          pd.concat([pd.Series([1]),
                     pd.Series([2])]).tolist() == [1,2])

    check("dataframe_append", lambda:
          pd.concat([pd.DataFrame({"x":[1]}),
                     pd.DataFrame({"x":[2]})])
          ["x"].tolist() == [1,2])

    check("series_iteritems", lambda:
          list(pd.Series([1,2]).items()) ==
          [(0,1),(1,2)])

    check("dataframe_iteritems", lambda:
          [(k,v.tolist()) for k,v in
           pd.DataFrame({"x":[1]}).items()] ==
          [("x",[1])])

    check("dataframe_lookup", lambda:
          pd.DataFrame({"x":[1]}).loc[0,"x"] == 1)

    for name in ["kmeans_full", "kmeans_auto"]:
        check(name, lambda:
              np.isclose(
                  KMeans(n_clusters=2,
                         algorithm="lloyd",
                         n_init=10,
                         random_state=42)
                  .fit(X).inertia_, 1.0))

    check("adaboost_base_estimator", lambda:
          np.array_equal(
              AdaBoostClassifier(
                  estimator=DecisionTreeClassifier(),
                  random_state=42
              ).fit(X,y).predict(X), y))

    check("bagging_base_estimator", lambda:
          np.array_equal(
              BaggingClassifier(
                  estimator=DecisionTreeClassifier(),
                  n_estimators=100,
                  random_state=42
              ).fit(X,y).predict(X), y))

    check("onehot_sparse", lambda:
          np.array_equal(
              OneHotEncoder(sparse_output=False)
              .fit_transform(X), np.eye(4)))

    check("linear_normalize", lambda:
          np.allclose(
              make_pipeline(
                  StandardScaler(),
                  LinearRegression()
              ).fit(X,y).predict(X),
              [-0.1,0.3,0.7,1.1]))

    class ConstantModel(BaseModel):
        value: Literal[1] = 1

    class PatternModel(BaseModel):
        value: str = Field(pattern="^[a-z]+$")

    def rejects(model, value):
        try:
            model(value=value)
            return False
        except ValidationError:
            return True

    check("field_const", lambda:
          ConstantModel(value=1).value == 1
          and rejects(ConstantModel, 2))

    check("field_regex", lambda:
          PatternModel(value="abc").value == "abc"
          and rejects(PatternModel, "123"))

print(json.dumps({
    "tests": len(results),
    "passed": sum(r["status"] == "PASS"
                  for r in results),
    "results": results
}, indent=2))
