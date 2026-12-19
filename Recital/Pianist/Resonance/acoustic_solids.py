"""Read the mechanical solids used by this calibrated instrument in memory."""
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

ARCHIVE = Path(__file__).resolve().parents[2] / "Work/Validation/AcousticSolids.zip"


@lru_cache(maxsize=1)
def _bundle():
    return ZipFile(ARCHIVE, "r")


def read_component(name):
    if not name or "/" in name or "\\" in name or not name.endswith(".lod"):
        raise ValueError("Expected the name of a single acoustic component")
    return _bundle().read(name)
