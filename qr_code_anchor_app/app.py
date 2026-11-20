import csv
import json
from pathlib import Path
from datetime import datetime, timezone

from flask import Flask, render_template, abort, request

app = Flask(__name__)

BASE_DIR = Path(__file__).parent
LOG_DIR = BASE_DIR / "logs"
LOG_PATH = None
CONFIG_FILE = BASE_DIR / "config.json"

# --- Known QR codes ---
# Loaded from JSON file:
#   code_id: [description, x, y, z]
with CONFIG_FILE.open("r", encoding="utf-8") as f:
    _data = json.load(f)
KNOWN_CODES = {
    code_id: (desc, x, y, z)
    for code_id, (desc, x, y, z) in _data["known_codes"].items()
}
ALLOWED_CLIENT_IPS = set(_data["allowed_client_ips"])


def init_csv():
    """Ensure CSV exists with correct header and timestamped filename."""
    global LOG_PATH
    # Initialize timestamped CSV path once, when the log is first created
    if LOG_PATH is None:
        ts_str = datetime.now(timezone.utc).strftime("%Y%m%d_%H-%M-%S")
        LOG_PATH = LOG_DIR / f"{ts_str}_qr_scans.csv"

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    if not LOG_PATH.exists():
        with LOG_PATH.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["ts_utc", "ts_unix", "code_id", "x", "y", "z", "client_ip"])


def append_scan_to_csv(ts_utc, ts_unix, code_id, x, y, z, client_ip):
    """Write one scan entry to CSV."""
    with LOG_PATH.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([ts_utc, ts_unix, code_id, x, y, z, client_ip])


def get_client_ip() -> str:
    """Return the client's real IP."""
    xff = request.headers.get("X-Forwarded-For")
    if xff:
        return xff.split(",")[0].strip()
    return request.remote_addr or ""


# Flask 3 removed before_first_request; initialize once at startup.
init_csv()


@app.route("/qr/<code_id>")
def qr_hit(code_id):
    # 1) Validate QR code
    if code_id not in KNOWN_CODES:
        abort(404)

    desc, x, y, z = KNOWN_CODES[code_id]

    # 2) Validate client
    client_ip = get_client_ip()
    if client_ip not in ALLOWED_CLIENT_IPS:
        return render_template("forbidden.html", client_ip=client_ip), 403

    # 3) Log to CSV
    # Timezone-aware UTC time: .timestamp() is then the true Unix time regardless of
    # the server's local timezone.
    now = datetime.now(timezone.utc)
    ts_utc = now.replace(tzinfo=None).isoformat()
    ts_unix = f"{now.timestamp():.6f}"
    append_scan_to_csv(ts_utc, ts_unix, code_id, x, y, z, client_ip)

    # 4) Return confirmation page
    return render_template(
        "qr_hit.html",
        code_id=code_id,
        desc=desc,
        x=x,
        y=y,
        z=z,
        ts=ts_utc,
        client_ip=client_ip,
    )


if __name__ == "__main__":
    # debug=False: the Werkzeug debugger must not be reachable from the network.
    app.run(host="0.0.0.0", port=5000, debug=False)
