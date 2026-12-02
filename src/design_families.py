"""
Design-family grouping for cross-validation.

Several assemblies are near-duplicates or variants of the same design (e.g. Arm_V2 vs
Arm_V2.5 differ in 5/37 labels and score identically when split across folds). Grouping
by assembly name alone leaks such families across train/test. The fold builders therefore
treat a whole family as ONE unit: all its variants land in the same fold (and on the same
side of an inner validation split).

Assemblies not listed here form their own singleton family.
"""
import os

FAMILIES = {
    "Arm_V2":              "Arm",
    "Arm_V2.5":            "Arm",
    "small-scara_STS3215": "small-scara",
    "small-scara_nema17":  "small-scara",
    "small-scara_rds312":  "small-scara",
    "small-scara_robot":   "small-scara",
    "servo-mg90s":         "servo",
    "servo-rcxaz-9g":      "servo",
}

# GROUP_FAMILIES=0 reproduces the legacy per-assembly folds (for paired comparison
# with runs archived before family grouping).
GROUP_FAMILIES = os.environ.get("GROUP_FAMILIES", "1") == "1"


def family_of(name: str) -> str:
    return FAMILIES.get(name, name) if GROUP_FAMILIES else name


def group_units(names):
    """Ordered {family: [assemblies]} for the given assembly names."""
    units = {}
    for n in names:
        units.setdefault(family_of(n), []).append(n)
    return units
