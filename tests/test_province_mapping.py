"""Unit tests for Vietnamese province to region mapping."""

import pytest

from vietnamese_dialect_classification.data.province_mapping import (
    ProvinceMapper,
    normalize_province_key,
    strip_accents,
)


def test_strip_accents() -> None:
    """Test Vietnamese accent stripping functionality."""
    assert strip_accents("Hà Nội") == "Ha Noi"
    assert strip_accents("Đà Nẵng") == "Da Nang"
    assert strip_accents("Đắk Lắk") == "Dak Lak"


def test_normalize_province_key() -> None:
    """Test normalization of province strings to lookup keys."""
    assert normalize_province_key("Thành phố Hà Nội") == "hanoi"
    assert normalize_province_key("Tỉnh Bà Rịa - Vũng Tàu") == "bariavungtau"
    assert normalize_province_key("TP. Hồ Chí Minh") == "hochiminh"


def test_province_mapper_63_provinces() -> None:
    """Verify that all 63 provinces are mapped to North, Central, or South."""
    mapper = ProvinceMapper()
    regions_info = mapper.regions_info

    north_provinces = regions_info["North"]["provinces"]
    central_provinces = regions_info["Central"]["provinces"]
    south_provinces = regions_info["South"]["provinces"]

    total_provinces = len(north_provinces) + len(central_provinces) + len(south_provinces)
    assert total_provinces == 63, f"Expected 63 provinces, got {total_provinces}"
    assert len(north_provinces) == 25
    assert len(central_provinces) == 19
    assert len(south_provinces) == 19

    # Check dataset province names
    assert mapper.get_region("HaNoi") == "North"
    assert mapper.get_label("HaNoi") == 0

    assert mapper.get_region("ThuaThienHue") == "Central"
    assert mapper.get_label("ThuaThienHue") == 1

    assert mapper.get_region("CanTho") == "South"
    assert mapper.get_label("CanTho") == 2


def test_province_mapper_data_names() -> None:
    """Verify that dataset names and accent-normalized names map correctly."""
    mapper = ProvinceMapper()

    assert mapper.get_region("HoChiMinh") == "South"
    assert mapper.get_region("DaNang") == "Central"
    assert mapper.get_region("DakLak") == "Central"
    assert mapper.get_region("BaRiaVungTau") == "South"
    assert mapper.get_region("Hà Nội") == "North"
    assert mapper.get_region("Đà Nẵng") == "Central"


def test_unknown_province_raises_key_error() -> None:
    """Verify that an unknown province name raises a KeyError."""
    mapper = ProvinceMapper()
    with pytest.raises(KeyError):
        mapper.map_province("NonExistentProvinceXYZ")
