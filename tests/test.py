import pytest
from src.data_preprocessing import preprocess_image

def test_preprocess_image_shape():
    """Test that preprocessed image has correct shape."""
    img = preprocess_image('test_image.jpg', target_size=(224, 224))
    assert img.shape == (1, 224, 224, 3)

def test_preprocess_image_normalization():
    """Test that pixel values are normalized."""
    img = preprocess_image('test_image.jpg')
    assert img.min() >= 0.0
    assert img.max() <= 1.0