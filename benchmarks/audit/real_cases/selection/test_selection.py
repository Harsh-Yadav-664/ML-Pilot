from reproduce import replay


def test_reference_accuracies():
    for pooled, expected in [(True, 0.76), (False, 0.5)]:
        train, test, value = replay(pooled)
        assert train.index.intersection(test.index).empty
        assert len(train) == 150 and len(test) == 50
        assert value == expected
