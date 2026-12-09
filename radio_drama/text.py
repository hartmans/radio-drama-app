"""Shared text transformations for model and analysis boundaries."""

_ASCII_PUNCTUATION_TRANSLATION = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201b": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u201f": '"',
        "\u2013": "--",
        "\u2014": "---",
        "\u2026": "...",
    }
)


def normalize_text_punctuation(text: str, *, preserve_em_dash: bool = False) -> str:
    """Return text with common typographic punctuation replaced by ASCII forms.

    Single and double typographic quotation marks become ``'`` and ``"``,
    en and em dashes become ``--`` and ``---``, and the ellipsis character
    becomes ``...``. With ``preserve_em_dash``, only U+2014 is left unchanged;
    all other conversions still apply. Other text is preserved.
    """

    translation = _ASCII_PUNCTUATION_TRANSLATION
    if preserve_em_dash:
        translation = {key: value for key, value in translation.items() if key != ord("—")}
    return text.translate(translation)


__all__ = ["normalize_text_punctuation"]
