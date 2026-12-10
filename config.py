"""Where Photo People keeps its data, and the user's settings (which folders to look in)."""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("PHOTO_PEOPLE_DATA") or os.path.join(HERE, "data")   # everything personal lives here
os.makedirs(DATA, exist_ok=True)
DB = os.path.join(DATA, "people.db")
SETTINGS = os.path.join(DATA, "settings.json")
STATUS = os.path.join(DATA, "scan_status.json")
STOP = os.path.join(DATA, "STOP")
MODELS = os.path.join(HERE, "models")
PORT = int(os.environ.get("PHOTO_PEOPLE_PORT") or 8770)

# use_gpu: false skips the graphics card (some drivers crash under long face scans); NPU and CPU are still used
DEFAULTS = {"folders": [], "use_gpu": True}


def load():
    try:
        with open(SETTINGS, encoding="utf-8") as f:
            return {**DEFAULTS, **json.load(f)}
    except FileNotFoundError:
        return dict(DEFAULTS)


def save(s):
    tmp = SETTINGS + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(s, f, ensure_ascii=False, indent=1)
    os.replace(tmp, SETTINGS)
