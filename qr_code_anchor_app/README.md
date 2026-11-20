# QR Code Anchor Logger

This folder contains the anchor-visit logger of the paper *Wi-Fi-based Positioning: A Channel Charting App*. It produces the anchor visits dataset 𝒟^anc = {(t^anc_m, a_m)}: every time the user scans the QR code installed at an anchor location, the time of the visit and the known location of that anchor are logged.

## How it works

Each QR code encodes a URL that points to a small Flask server running on the same network as the smartphone:

```
smartphone camera scans QR code at anchor k
  -> browser opens http://<server-ip>:5000/qr/<k>
  -> server looks up the anchor location a(k) in config.json
  -> server appends (time, k, a(k), client IP) to a CSV log
  -> browser shows a confirmation page
```

- **Timestamp t^anc_m:** the time at which the server receives the request, taken from the server's clock in UTC. To combine the log with the CSI data, the server clock and the clocks of the Wi-Fi sniffers must be synchronized (e.g., via NTP).
- **Anchor location a_m:** looked up from `config.json` via the code ID encoded in the URL, so the location never has to be entered by the user.
- **Client IP filter:** only scans from the IP addresses listed in `config.json` are logged. In the measurement campaign, this is the IP of the smartphone that acts as the Wi-Fi UE, i.e., the device whose uplink CSI is captured by the sniffers. Give that device a fixed IP address (e.g., a DHCP reservation).

## Files

| File | Content |
|---|---|
| `app.py` | Flask server: validates code and client IP, logs the scan, returns the confirmation page |
| `generate_qr_codes.py` | Creates one printable PNG per anchor (QR code + description) in `qr_codes/` |
| `config.json` | Anchor locations and allowed client IPs (see below) |
| `templates/qr_hit.html` | Confirmation page shown after a logged scan |
| `templates/forbidden.html` | Page shown when the client IP is not allowed (HTTP 403) |

## Configuration

`config.json` maps each code ID to a description and the anchor location in meters, in the same coordinate frame as the floor plan:

```json
{
  "known_codes": {
    "<code_id>": ["<description>", x, y, z]
  },
  "allowed_client_ips": ["<UE IP address>"]
}
```

The `config.json` in this folder is a minimal example with three anchors. The 42 anchor locations of the paper's measurement campaign come with the dataset, available at caez.ee.ethz.ch: the `anc-pos` entries of `caez-wifi-hallway-proximity-labels.json` have the same format as `known_codes` here (`"<code_id>": ["<description>", x, y, z]`). The z coordinate is logged but not used, since the paper considers 2D positioning.

## Log format

The server writes one CSV file per run to `logs/<UTC start time>_qr_scans.csv`, with one row per logged scan:

| Column | Content |
|---|---|
| `ts_utc` | Scan time, ISO 8601, UTC |
| `ts_unix` | Scan time, Unix time in seconds (same instant as `ts_utc`) |
| `code_id` | Code ID of the scanned anchor |
| `x`, `y`, `z` | Anchor location in meters |
| `client_ip` | IP address of the scanning device |

For the dataset, each CSI sample recorded within T^a = 1 s before a scan is "proximity"-labeled with that scan's anchor location (the anchor-vicinity set 𝒜_m in the paper); all other samples remain unlabeled. The log of the paper's measurement campaign, `20260314_17-39-03_qr_scans.csv` (616 anchor visits), is part of the dataset files at caez.ee.ethz.ch.

## Usage

1. Make sure the server clock is synchronized via NTP, like the clocks of the Wi-Fi sniffers.

2. Install the dependencies (Python 3.9 or newer):

   ```bash
   python -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

3. Edit `config.json`: the anchor locations and the IP address of the smartphone.

4. Start the server:

   ```bash
   python app.py
   ```

   It listens on port 5000 on all network interfaces.

5. Generate the QR codes, passing the server's IP address as seen from the smartphone:

   ```bash
   python generate_qr_codes.py <server-ip>
   ```

   This writes `qr_codes/<code_id>.png` for every anchor in `config.json`, each encoding `http://<server-ip>:5000/qr/<code_id>`. Print them and install each one at its anchor location.

6. Connect the smartphone to the Wi-Fi network and scan the QR code whenever you visit an anchor location. A confirmation page with the anchor and the logged time appears for every logged scan.

## Notes

- Every request to `/qr/<code_id>` is logged, so reloading the confirmation page logs the visit again.
- The client IP is taken from the `X-Forwarded-For` header if present. This is meant for a trusted lab network, not for deployment on the open internet.
- `app.py` uses Flask's built-in development server, which is sufficient for a single user logging scans.
