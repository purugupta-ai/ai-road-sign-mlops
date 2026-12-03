import random

from PIL import Image, ImageEnhance

from src.validation.near_duplicates import best_distance, build_groups, hamming, hash_image_file

SIDE = 16


def make_pattern(seed, size=(160, 160)):
    """A smooth random picture (structure at thumbnail scale), different for every seed."""
    rng = random.Random(seed)
    small = Image.new("L", (8, 8))
    small.putdata([rng.randint(40, 200) for _ in range(64)])
    return small.resize(size, Image.Resampling.BICUBIC).convert("RGB")


def hashes_of(tmp_path, name, image):
    path = tmp_path / name
    image.save(path)
    return hash_image_file(path, SIDE)


def test_identical_images_have_distance_zero(tmp_path):
    a = hashes_of(tmp_path, "a.png", make_pattern(1))
    b = hashes_of(tmp_path, "b.png", make_pattern(1))
    assert best_distance(a["identity"], b) == (0, "identity")


def test_unrelated_images_are_far_apart(tmp_path):
    a = hashes_of(tmp_path, "a.png", make_pattern(1))
    b = hashes_of(tmp_path, "b.png", make_pattern(2))
    distance, _ = best_distance(a["identity"], b)
    assert distance > 60            # out of 256 bits


def test_horizontally_flipped_copy_is_matched_through_the_flip_variant(tmp_path):
    original = make_pattern(1)
    a = hashes_of(tmp_path, "a.png", original)
    b = hashes_of(tmp_path, "b.png", original.transpose(Image.Transpose.FLIP_LEFT_RIGHT))
    assert hamming(a["identity"], b["identity"]) > 40     # a plain comparison would miss it
    distance, variant = best_distance(a["identity"], b)
    assert distance <= 8 and variant == "hflip"


def test_brightness_change_stays_close(tmp_path):
    original = make_pattern(1)
    a = hashes_of(tmp_path, "a.png", original)
    b = hashes_of(tmp_path, "b.png", ImageEnhance.Brightness(original).enhance(1.15))
    distance, _ = best_distance(a["identity"], b)
    assert distance <= 16


def test_exif_rotation_is_applied_before_hashing(tmp_path):
    upright = make_pattern(3, (200, 120))
    upright.save(tmp_path / "upright.png")
    sideways = upright.transpose(Image.Transpose.ROTATE_90)       # how the camera stored it
    exif = Image.Exif()
    exif[274] = 6                                                  # "rotate to view upright"
    sideways.save(tmp_path / "with_exif.jpg", "JPEG", quality=95, exif=exif)
    sideways.save(tmp_path / "no_exif.jpg", "JPEG", quality=95)
    up = hash_image_file(tmp_path / "upright.png", SIDE)
    with_exif = hash_image_file(tmp_path / "with_exif.jpg", SIDE)
    no_exif = hash_image_file(tmp_path / "no_exif.jpg", SIDE)
    assert hamming(up["identity"], with_exif["identity"]) <= 16
    assert hamming(up["identity"], no_exif["identity"]) > 40      # control: without EXIF it differs


def test_transparent_png_can_be_hashed(tmp_path):
    rgba = Image.new("RGBA", (120, 90), (0, 0, 0, 0))
    rgba.paste((200, 30, 30, 255), (30, 20, 90, 70))
    path = tmp_path / "t.png"
    rgba.save(path)
    result = hash_image_file(path, SIDE)
    assert set(result) == {"identity", "hflip", "vflip", "rot180"}


def test_groups_follow_chains_and_respect_the_threshold():
    ids = ["a", "b", "c", "d", "e"]
    pairs = [("a", "b", 3, "identity"), ("b", "c", 5, "identity"), ("d", "e", 40, "identity")]
    tight = build_groups(ids, pairs, 10)
    assert tight["a"] == tight["b"] == tight["c"]
    assert tight["d"] != tight["e"]
    loose = build_groups(ids, pairs, 50)
    assert loose["d"] == loose["e"] and loose["a"] != loose["d"]


def test_group_labels_are_deterministic():
    ids = ["x", "y", "z"]
    pairs = [("y", "z", 2, "identity")]
    assert build_groups(ids, pairs, 10) == build_groups(list(reversed(ids)), pairs, 10)