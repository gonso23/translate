# set_paths.py (am besten am Skriptanfang importieren)
import os, pathlib

WORKDIR = pathlib.Path(__file__).resolve().parent
CACHE = str(WORKDIR / "Model_cache")

print("path loded")

# Wichtig: vor Imports setzen
os.environ["HF_HOME"] = CACHE               # Root für alle HF-Caches
os.environ["HF_HUB_CACHE"] = str(pathlib.Path(CACHE) / "hub")  # explizit Hub-Cache
# TRANSFORMERS_CACHE ist veraltet; HF_HOME wird empfohlen (>= v4.36)  # FYI

# Optional: Windows-Symlink-Warnung unterdrücken (kein Einfluss auf Speicherort)
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"