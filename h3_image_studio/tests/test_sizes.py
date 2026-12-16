from h3_image_studio import sizes


def test_square_sizes_match_comfy_resolution_selector():
    assert sizes.ratio_size("1:1", 1) == (1024, 1024)
    assert sizes.ratio_size("1:1", 16) == (4096, 4096)


def test_ratio_sizes_are_on_the_32_grid_and_near_the_target_area():
    for ratio in sizes.RATIOS:
        for mp in sizes.MEGAPIXELS:
            w, h = sizes.ratio_size(ratio, mp)
            assert w % 32 == 0 and h % 32 == 0
            assert abs(w * h / (mp * 1048576) - 1) < 0.06, (ratio, mp, w, h)


def test_fit_size_keeps_the_aspect_of_the_picture():
    w, h = sizes.fit_size(3000, 2000, 4)
    assert w % 32 == 0 and h % 32 == 0
    assert abs((w / h) / 1.5 - 1) < 0.01
    assert abs(w * h / (4 * 1048576) - 1) < 0.12


def test_fit_size_of_a_picture_already_on_target_is_unchanged():
    assert sizes.fit_size(1024, 1024, 1) == (1024, 1024)
