"""Explicit serving array capacities, independent of training implementation."""


def validate(layout):
    if not isinstance(layout, dict) or set(layout) != {"version", "array_widths"}:
        raise ValueError("export input layout requires version and array_widths")
    if layout["version"] != "padded-struct/v1":
        raise ValueError("unsupported export input layout")
    widths = layout["array_widths"]
    if not isinstance(widths, dict) or any(
        not isinstance(name, str)
        or not name
        or name.endswith("__length")
        or type(width) is not int
        or not 0 < width <= 10000
        for name, width in widths.items()
    ):
        raise ValueError("invalid serving array width")
    return widths
