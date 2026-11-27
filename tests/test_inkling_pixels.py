"""What an image costs Inkling 2, and how one is made to fit: scaled down
and turned upright before the model's reader opens it (PIL only, no MLX)."""
import io
import math

import pytest

Image = pytest.importorskip("PIL.Image")

from mlxh.loader import _fitted, _image_id, _upright_fitted

CEILING = 4194304  # the default max_image_pixels: 2048 x 2048


def blocks(high, wide, block=40):
    return math.ceil(high / block) * math.ceil(wide / block)


@pytest.mark.parametrize("height,width,ceiling", [
    (3024, 4032, CEILING), (4032, 3024, CEILING), (1000, 1000, 65536), (2048, 2049, CEILING),
])
def test_a_larger_image_is_scaled_down_to_the_ceiling(height, width, ceiling):
    high, wide = _fitted(height, width, ceiling)
    assert ceiling * 0.99 < high * wide <= ceiling  # no smaller than it has to be
    assert abs(wide / high - width / height) / (width / height) < 0.01


@pytest.mark.parametrize("ceiling", [CEILING, None, 0])
def test_an_image_within_the_ceiling_keeps_its_size(ceiling):
    assert _fitted(2048, 2048, ceiling) == (2048, 2048)
    assert _fitted(1, 1, ceiling) == (1, 1)


def test_a_sliver_keeps_at_least_one_pixel_each_way():
    for high, wide in (_fitted(1, 500000, 65536), _fitted(500000, 1, 65536)[::-1]):
        assert high == 1 and 65536 * 0.95 < wide <= 65536
    assert _fitted(10, 100000, 65536) == (2, 25600)


@pytest.mark.parametrize("height,width", [
    (1, 4194304), (4194304, 1), (41, 100000), (2, 2000000), (3024, 4032), (2048, 2048),
    (1024, 4096), (40, 104857), (13000, 13000),
])
def test_no_image_costs_more_tokens_than_a_square_one_at_the_ceiling(height, width):
    """4,194,304 x 1 pixels is within the ceiling, yet padded to whole
    40-pixel blocks it would be 104,858 tokens and a 2 GB array."""
    high, wide = _fitted(height, width, CEILING, block=40)
    assert blocks(high, wide) <= 52 * 52 == blocks(2048, 2048)
    assert high * wide <= CEILING
    assert blocks(high, wide) > 52 * 52 * 0.85  # and no smaller than it has to be


@pytest.mark.parametrize("height,width", [(2048, 2048), (1024, 4096), (40, 104840), (1, 100000)])
def test_images_that_fit_their_blocks_keep_their_size(height, width):
    assert _fitted(height, width, CEILING, block=40) == (height, width)


def saved(image, fmt="PNG", **options):
    buffer = io.BytesIO()
    image.save(buffer, fmt, **options)
    buffer.seek(0)
    return buffer


def test_an_image_that_fits_is_handed_over_untouched(tmp_path):
    path = tmp_path / "small.png"
    Image.new("RGB", (80, 40), "red").save(path)
    assert _upright_fitted(str(path), CEILING, 40) == str(path)
    assert _upright_fitted(str(path), None) == str(path)


def test_a_large_image_is_scaled_before_the_reader_sees_it():
    ready = _upright_fitted(saved(Image.new("RGB", (400, 200), "red")), 20000)
    with Image.open(ready) as image:
        assert image.size == (200, 100) and image.mode == "RGB"
        assert image.getpixel((5, 5)) == (255, 0, 0)


def test_scaling_averages_rather_than_picks_pixels():
    stripes = Image.new("L", (400, 400), 0)
    for x in range(0, 400, 2):  # one-pixel white columns on black
        stripes.paste(255, (x, 0, x + 1, 400))
    with Image.open(_upright_fitted(saved(stripes), 10000)) as image:
        low, high = image.convert("L").getextrema()
    assert 100 < low and high < 155  # a quarter-size copy is an even grey


def test_transparency_survives_the_scaling_for_the_reader_to_composite():
    see_through = Image.new("RGBA", (400, 200), (0, 0, 255, 0))
    with Image.open(_upright_fitted(saved(see_through), 20000)) as image:
        assert image.mode == "RGBA" and image.size == (200, 100)
        assert image.getpixel((5, 5))[3] == 0


def test_a_palette_image_is_scaled_in_full_colour():
    palette = Image.new("RGB", (400, 200), (10, 200, 30)).convert("P")
    with Image.open(_upright_fitted(saved(palette), 20000)) as image:
        assert image.mode == "RGB" and image.size == (200, 100)


def turned(orientation, size=(400, 200)):
    """A photo as a camera stores it: pixels one way, the rotation in EXIF."""
    photo = Image.new("RGB", size, "white")
    photo.paste((255, 0, 0), (0, 0, 40, 40))  # a red corner, top left as stored
    exif = Image.Exif()
    exif[0x0112] = orientation
    return saved(photo, "JPEG", exif=exif, quality=95)


def test_a_photo_taken_sideways_is_turned_upright():
    with Image.open(_upright_fitted(turned(6), CEILING, 40)) as image:
        assert image.size == (200, 400)  # stored 400 x 200, shown rotated
        red, _, blue = image.getpixel((190, 10))  # the red corner is now top right
        assert red > 200 and blue < 60
        assert image.getexif().get(0x0112, 1) == 1  # and not turned a second time


def test_a_photo_stored_upright_is_handed_over_untouched():
    for orientation in (1, 0, 9):  # upright, and two values that mean nothing
        photo = turned(orientation)
        assert _upright_fitted(photo, CEILING, 40) is photo


def test_a_turned_photo_is_measured_after_turning():
    with Image.open(_upright_fitted(turned(6, size=(4000, 40)), CEILING, 40)) as image:
        assert image.size == (40, 4000)  # 100 tokens either way up: no scaling


def test_a_file_that_is_no_image_raises_for_the_runner_to_report():
    with pytest.raises(OSError):
        _upright_fitted(io.BytesIO(b"this is not an image"), CEILING)


class Pixels:
    def __init__(self, shape, fill):
        self.shape, self.fill = shape, fill

    def tobytes(self):
        return bytes([self.fill]) * 16


def test_an_image_id_follows_the_pixels_and_the_shape():
    assert _image_id(Pixels((40, 80, 3), 7)) == _image_id(Pixels((40, 80, 3), 7)) < 0
    assert _image_id(Pixels((40, 80, 3), 7)) != _image_id(Pixels((40, 80, 3), 8))
    assert _image_id(Pixels((40, 80, 3), 7)) != _image_id(Pixels((80, 40, 3), 7))
