import joblib
import numpy as np

from src.revised_model import PriorWeightedKNN, WeightedBlocks


def test_weighted_blocks_preserve_input():
    features = np.ones((2, 159), dtype=np.float32)
    transformed = WeightedBlocks().transform(features)
    assert np.all(features == 1)
    assert np.allclose(transformed[:, :152], 0.7 / np.sqrt(152))
    assert np.allclose(transformed[:, 152:], 1 / np.sqrt(7))


def test_weighted_knn_serializes(tmp_path):
    features = np.array([[0.0], [0.1], [0.2], [1.0], [1.1], [1.2]])
    labels = np.array(['Apple', 'Apple', 'Apple', 'Pear', 'Pear', 'Pear'])
    model = PriorWeightedKNN().fit(features, labels)
    path = tmp_path / 'model.joblib'
    joblib.dump(model, path)
    restored = joblib.load(path)
    assert restored.predict(np.array([[0.05], [1.05]])).tolist() == ['Apple', 'Pear']
