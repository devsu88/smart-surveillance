"""Configuration loading: the packaged defaults, or a YAML file given by the user."""

from importlib import resources

import yaml

COCO_NAMES = {1: "Person", 2: "Bicycle", 3: "Car", 4: "Motorcycle", 6: "Bus", 8: "Truck"}


def load_config(path=None):
    """Load a YAML config. With no path, the defaults shipped in the package are used."""
    if path is None:
        text = resources.files("smart_surveillance").joinpath("default_config.yaml").read_text(encoding="utf-8")
        return yaml.safe_load(text)
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)
