import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from voyage.api import create_app
from voyage.model import FEATURES, load_flights, pipeline, split_groups


def test_pipeline_handles_unknown_categories():
    x = pd.DataFrame([["A", "B", "economic", "X", 1, 100],
                      ["B", "A", "premium", "Y", 2, 200]], columns=FEATURES)
    model = pipeline(Ridge(solver="lsqr")).fit(x, [100, 200])
    x.loc[0, "from"] = "unseen"
    assert len(model.predict(x)) == 2


def test_api_validation():
    client = create_app().test_client()
    assert client.post("/predict", json={}).status_code == 400
    assert client.post("/predict", data="bad").status_code == 400


def test_missing_columns(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("price\n10\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Missing columns"):
        load_flights(path)


def test_split_groups_keep_trips_and_features_together():
    df = pd.DataFrame([
        ["A", "B", "economic", "X", 1, 100, 1],
        ["B", "A", "economic", "X", 1, 100, 1],
        ["B", "A", "economic", "X", 1, 100, 2],
        ["C", "D", "premium", "Y", 2, 200, 3],
    ], columns=FEATURES + ["travelCode"])
    groups = split_groups(df)
    assert groups[0] == groups[1] == groups[2]
    assert groups[3] != groups[0]

