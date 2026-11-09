"""Province-to-region mapping for Vietnamese dialect classification."""

import json
import re
import unicodedata
from collections.abc import Iterable
from pathlib import Path

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "province_to_region.json"


def strip_accents(text: str) -> str:
    """Remove Vietnamese diacritics and normalize unicode characters.

    Args:
        text: Input string with accents.

    Returns:
        String without diacritic marks.
    """
    decomposed = unicodedata.normalize("NFD", text)
    without_marks = "".join(char for char in decomposed if unicodedata.category(char) != "Mn")
    # Handle Vietnamese 'đ' / 'Đ'
    without_marks = without_marks.replace("đ", "d").replace("Đ", "D")
    return unicodedata.normalize("NFC", without_marks)


def normalize_province_key(name: str) -> str:
    """Normalize a province name string for lookup matching.

    Args:
        name: Raw province name or code.

    Returns:
        Alphanumeric lowercase normalized key.
    """
    cleaned = strip_accents(str(name).strip().lower())
    # Remove prefix words like "tinh", "thanh pho", "tp", "tp."
    cleaned = re.sub(r"^(tinh|thanh pho|tp\.?)\s+", "", cleaned)
    # Remove all non-alphanumeric characters
    return re.sub(r"[^a-z0-9]", "", cleaned)


class ProvinceMapper:
    """Maps Vietnamese provinces to broad geographical regions (North, Central, South).

    Attributes:
        config_path: Path to the JSON configuration file defining regions and aliases.
    """

    def __init__(self, config_path: str | Path | None = None) -> None:
        """Initialize ProvinceMapper with configuration.

        Args:
            config_path: Optional custom path to province_to_region.json.

        Raises:
            FileNotFoundError: If the configuration file is missing.
        """
        self.config_path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
        if not self.config_path.exists():
            raise FileNotFoundError(f"Province mapping file not found at {self.config_path}")

        with open(self.config_path, encoding="utf-8") as file:
            data = json.load(file)

        self.regions_info = data.get("regions", data)

        # Build normalized lookup table: normalized_key -> (canonical_province, region, name_vi, id)
        self._lookup: dict[str, tuple[str, str, str, int]] = {}
        for region_name, region_meta in self.regions_info.items():
            region_id = region_meta["id"]
            name_vi = region_meta["name_vi"]
            for province in region_meta["provinces"]:
                canonical = province
                key = normalize_province_key(province)
                self._lookup[key] = (canonical, region_name, name_vi, region_id)

    def map_province(self, province_name: str) -> tuple[str, str, str, int]:
        """Map a province string to canonical name and region info.

        Args:
            province_name: Name or abbreviation of province.

        Returns:
            Tuple of (canonical_name, region_en, region_vi, region_id).

        Raises:
            KeyError: If the province cannot be identified.
        """
        key = normalize_province_key(province_name)
        if key in self._lookup:
            return self._lookup[key]

        raise KeyError(
            f"Unable to map province '{province_name}' (normalized: '{key}') to any known region."
        )

    def get_region(self, province_name: str) -> str:
        """Get English region name for a province ('North', 'Central', 'South').

        Args:
            province_name: Name or abbreviation of province.

        Returns:
            Region name string ('North', 'Central', or 'South').
        """
        _, region_en, _, _ = self.map_province(province_name)
        return region_en

    def get_label(self, province_name: str) -> int:
        """Get integer class label for a province (0=North, 1=Central, 2=South).

        Args:
            province_name: Name or abbreviation of province.

        Returns:
            Integer class label (0, 1, or 2).
        """
        _, _, _, region_id = self.map_province(province_name)
        return region_id

    def validate_provinces(self, provinces: Iterable[str]) -> list[str]:
        """Validate an iterable of province names, returning any unmapped items.

        Args:
            provinces: Collection of province strings to test.

        Returns:
            List of unmapped province strings.
        """
        unmapped = []
        for prov in provinces:
            key = normalize_province_key(prov)
            if key not in self._lookup:
                unmapped.append(prov)
        return unmapped
