from model_pipeline import prepare_data, train_model


def test_prepare_data():
    X_train, X_test, y_train, y_test = prepare_data("adult.data")

    assert len(X_train) > 0
    assert len(X_test) > 0
    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)
    assert "income" not in X_train.columns


def test_train_model():
    X_train, X_test, y_train, y_test = prepare_data("adult.data")

    model = train_model(X_train, y_train)

    predictions = model.predict(X_test)

    assert model is not None
    assert len(predictions) == len(y_test)