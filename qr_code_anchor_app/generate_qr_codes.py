import sys
import json
from pathlib import Path

import qrcode
from PIL import Image, ImageDraw, ImageFont


BASE_DIR = Path(__file__).parent
CONFIG_FILE = BASE_DIR / "config.json"
OUTPUT_DIR = BASE_DIR / "qr_codes"

# Looked up by Pillow in the system font directories; falls back to Pillow's bundled font.
FONT_FILE = "DejaVuSans.ttf"
BASE_FONT_SIZE = 120
MIN_FONT_SIZE = 24
TEXT_HORIZONTAL_MARGIN = 20

def load_known_code_descriptions() -> dict[str, str]:
    """Load code IDs and descriptions from config.json."""
    with CONFIG_FILE.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return {
        code_id: values[0]
        for code_id, values in data["known_codes"].items()
    }


def build_url(host: str, code_id: str) -> str:
    """Build the QR URL for a given host and code ID."""
    # Flask app listens on port 5000 by default
    return f"http://{host}:5000/qr/{code_id}"


def load_font(size: int) -> ImageFont.FreeTypeFont:
    """Load FONT_FILE at the given size, or Pillow's bundled font if it is not installed."""
    try:
        return ImageFont.truetype(FONT_FILE, size)
    except OSError:
        return ImageFont.load_default(size=size)


def get_fitting_font(text: str, max_width: int) -> ImageFont.FreeTypeFont:
    """Return the largest font that keeps text within max_width."""
    for size in range(BASE_FONT_SIZE, MIN_FONT_SIZE - 1, -2):
        font = load_font(size)
        text_width = font.getbbox(text)[2]
        if text_width <= max_width:
            return font
    return load_font(MIN_FONT_SIZE)


def generate_qr_pngs(host: str) -> None:
    """Generate one PNG QR code per known code ID."""
    code_descriptions = load_known_code_descriptions()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for code_id, description in code_descriptions.items():
        url = build_url(host, code_id)

        # 1. Generate QR code image
        qr_img = qrcode.make(url).convert("RGB")

        # 2. Prepare text area
        max_text_width = qr_img.width - (2 * TEXT_HORIZONTAL_MARGIN)
        font = get_fitting_font(description, max_text_width)
        left, top, right, bottom = font.getbbox(description)
        text_width, text_height = right - left, bottom - top

        # 3. Create a new image with extra height for the text
        padding = 20        # space between QR and text
        margin = 40         # white border around text
        new_height = qr_img.height + text_height + padding + margin

        combined = Image.new("RGB", (qr_img.width, new_height), "white")

        # 4. Paste QR code on top
        combined.paste(qr_img, (0, 0))

        # 5. Draw the text centered
        draw = ImageDraw.Draw(combined)
        x = (combined.width - text_width) // 2 - left
        y = qr_img.height + padding - top
        draw.text((x, y), description, fill="black", font=font)

        # 6. Save
        output_path = OUTPUT_DIR / f"{code_id}.png"
        combined.save(output_path)
        print(f"Created {output_path} for URL: {url}")


def main(argv: list[str]) -> None:
    if len(argv) != 2:
        print("Usage: python generate_qr_codes.py <host_or_ip>")
        print("Example: python generate_qr_codes.py 192.168.3.104")
        sys.exit(1)

    host = argv[1]
    generate_qr_pngs(host)


if __name__ == "__main__":
    main(sys.argv)


