"""The colours of the app's theme, in .streamlit/config.toml: text in them stays readable.

Streamlit draws links, and the label of a primary button, in the primary colour, so it
has to keep the contrast WCAG 2.1 AA asks of normal text, 4.5:1, against the page and
the sidebar, and against the white of a button's label.
"""

from pathlib import Path

import pytest

tomllib = pytest.importorskip("tomllib")

APP = Path(__file__).resolve().parent.parent

#: Streamlit's own colours, where the theme leaves them out.
STREAMLIT = {"backgroundColor": "#ffffff", "secondaryBackgroundColor": "#f0f2f6"}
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


def theme() -> dict:
    return tomllib.loads((APP / ".streamlit" / "config.toml").read_text())["theme"]


def test_contrast_follows_the_definition():
    assert contrast("#000000", "#ffffff") == pytest.approx(21)
    assert contrast("#777777", "#ffffff") == pytest.approx(4.48, abs=0.01)


@pytest.mark.parametrize("background", ["backgroundColor", "secondaryBackgroundColor"])
def test_links_in_the_primary_colour_are_readable(background):
    colours = STREAMLIT | theme()
    assert contrast(colours["primaryColor"], colours[background]) >= AA


def test_the_label_of_a_primary_button_is_readable():
    assert contrast(theme()["primaryColor"], WHITE) >= AA
