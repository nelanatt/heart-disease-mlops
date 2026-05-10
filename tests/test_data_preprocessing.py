"""Unit tests for data preprocessing pipeline."""
import pytest
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data_preprocessing import load_raw_data, preprocess


@pytest.fixture
def raw_data():
    return load_raw_data()


def test_load_data_shape(raw_data):
    """Test that loaded data has expected shape."""
    assert raw_data.shape == (303, 14)


def test_missing_values_handled(raw_data):
    """Test that missing values in ca/thal are imputed correctly."""
    df = preprocess(raw_data)
    assert df.isnull().sum().sum() == 0


def test_target_binarization(raw_data):
    """Test that target values are 0 or 1 only."""
    df = preprocess(raw_data)
    assert set(df['target'].unique()) == {0, 1}


def test_no_num_column(raw_data):
    """Test that original 'num' column is replaced by 'target'."""
    df = preprocess(raw_data)
    assert 'num' not in df.columns
    assert 'target' in df.columns


def test_preprocessed_shape(raw_data):
    """Test that preprocessing preserves all rows."""
    df = preprocess(raw_data)
    assert df.shape[0] == 303
    assert df.shape[1] == 14  # 13 features + 1 target
