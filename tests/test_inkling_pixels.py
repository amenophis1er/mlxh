"""Scaling an image down to max_image_pixels, and telling images apart."""
import pytest

np = pytest.importorskip("numpy", reason="images are numpy arrays")
pytest.importorskip("PIL")

from mlxh.loader import _fit, _image_id


def image(height, width, fill=7):
    return np.full((height, width, 3), fill, np.uint8)


@pytest.mark.parametrize("height,width,ceiling", [
    (3024, 4032, 4194304), (4032, 3024, 4194304), (1000, 1000, 65536), (2048, 2049, 4194304),
])
def test_a_larger_image_is_scaled_down_to_the_ceiling(height, width, ceiling):
    fitted = _fit(image(height, width), ceiling)
    h, w, channels = fitted.shape
    assert channels == 3 and fitted.dtype == np.uint8
    assert ceiling * 0.99 < h * w <= ceiling  # no smaller than it has to be
    assert abs(w / h - width / height) / (width / height) < 0.01


def test_a_sliver_keeps_at_least_one_pixel_each_way():
    assert _fit(image(1, 500000), 65536).shape == (1, 65536, 3)
    assert _fit(image(500000, 1), 65536).shape == (65536, 1, 3)
    assert _fit(image(10, 100000), 65536).shape == (2, 25600, 3)


@pytest.mark.parametrize("ceiling", [4194304, None, 0])
def test_an_image_within_the_ceiling_is_left_alone(ceiling):
    original = image(2048, 2048)
    assert _fit(original, ceiling) is original


def test_scaling_keeps_the_picture():
    original = image(400, 400, fill=0)
    original[:, 200:] = 255
    fitted = _fit(original, 10000)
    assert fitted.shape == (100, 100, 3)
    assert fitted[50, 10].tolist() == [0, 0, 0] and fitted[50, 90].tolist() == [255, 255, 255]


def test_an_image_id_follows_the_pixels_and_the_shape():
    assert _image_id(image(40, 80)) == _image_id(image(40, 80)) < 0
    assert _image_id(image(40, 80)) != _image_id(image(40, 80, fill=8))
    assert _image_id(image(40, 80)) != _image_id(image(80, 40))
