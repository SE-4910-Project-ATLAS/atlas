import numpy as np

from app.privacy.blur import blur_regions


def _noise_image(height: int = 120, width: int = 160) -> np.ndarray:
    """A random image, so that pixelation always changes the pixels of a region."""
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)


def test_blur_changes_pixels_inside_box() -> None:
    image = _noise_image()

    result = blur_regions(image, [(40, 30, 40, 30)], padding=0.0)

    assert not np.array_equal(result[30:60, 40:80], image[30:60, 40:80])


def test_blur_leaves_pixels_outside_padded_box() -> None:
    image = _noise_image()

    # Box 40x30 with 25 % padding grows by 10 px left/right and 7-8 px top/bottom.
    result = blur_regions(image, [(40, 30, 40, 30)], padding=0.25)

    assert np.array_equal(result[:, :29], image[:, :29])
    assert np.array_equal(result[:, 91:], image[:, 91:])
    assert np.array_equal(result[:22, :], image[:22, :])
    assert np.array_equal(result[68:, :], image[68:, :])


def test_padding_enlarges_the_blurred_area() -> None:
    image = _noise_image()

    result = blur_regions(image, [(40, 30, 40, 30)], padding=0.25)

    # 5 px left of the box lies inside the padded area.
    assert not np.array_equal(result[30:60, 35:40], image[30:60, 35:40])


def test_box_partly_outside_image_is_clipped() -> None:
    image = _noise_image()

    result = blur_regions(image, [(140, 100, 50, 50)], padding=0.0)

    assert result.shape == image.shape
    assert not np.array_equal(result[100:, 140:], image[100:, 140:])


def test_box_completely_outside_image_is_ignored() -> None:
    image = _noise_image()

    result = blur_regions(image, [(500, 500, 20, 20)], padding=0.0)

    assert np.array_equal(result, image)


def test_empty_box_list_returns_identical_copy() -> None:
    image = _noise_image()

    result = blur_regions(image, [])

    assert np.array_equal(result, image)
    assert result is not image


def test_input_image_is_not_modified() -> None:
    image = _noise_image()
    original = image.copy()

    blur_regions(image, [(40, 30, 40, 30)])

    assert np.array_equal(image, original)
