"""The colours of the app's theme, in .streamlit/config.toml: text in them stays readable.

The theme has a light and a dark version. In each, the text and the primary colour,
which Streamlit draws links in, keep the contrast WCAG 2.1 AA asks of normal text,
4.5:1, against the page, the sidebar and code blocks. The light version's primary
colour is also the background of a primary button's white label.
"""

from pathlib import Path

import pytest

tomllib = pytest.importorskip("tomllib")

APP = Path(__file__).resolve().parent.parent

WHITE = "#ffffff"
AA = 4.5


def luminance(colour: str) -> float:
    """The relative luminance of a #rrggbb colour, as WCAG defines it."""
    channels = [int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    r, g, b = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(first: str, second: str) -> float:
    lighter, darker = sorted([luminance(first), luminance(second)], reverse=True)
    return (lighter + 0.05) / (darker + 0.05)


VERSIONS = ("light", "dark")
BACKGROUNDS = ("backgroundColor", "secondaryBackgroundColor", "codeBackgroundColor")


def theme(version: str) -> dict:
    """The colours of one version of the theme."""
    return tomllib.loads((APP / ".streamlit" / "config.toml").read_text())["theme"][version]


def test_contrast_follows_the_definition():
    assert contrast("#000000", "#ffffff") == pytest.approx(21)
    assert contrast("#777777", "#ffffff") == pytest.approx(4.48, abs=0.01)


@pytest.mark.parametrize("version", VERSIONS)
def test_each_version_sets_its_colours(version):
    assert {"primaryColor", "textColor", *BACKGROUNDS} <= set(theme(version))


@pytest.mark.parametrize("background", BACKGROUNDS)
@pytest.mark.parametrize("colour", ["primaryColor", "textColor"])
@pytest.mark.parametrize("version", VERSIONS)
def test_text_and_links_are_readable(version, colour, background):
    colours = theme(version)
    assert contrast(colours[colour], colours[background]) >= AA


def test_the_label_of_a_primary_button_is_readable():
    assert contrast(theme("light")["primaryColor"], WHITE) >= AA


def test_the_dark_version_is_dark():
    assert luminance(theme("dark")["backgroundColor"]) < luminance(theme("light")["backgroundColor"])
