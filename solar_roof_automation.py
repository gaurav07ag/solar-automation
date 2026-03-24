"""
Solar Roof Intelligence - EM Services
Using OpenAI GPT-4 Vision for AI Analysis
"""

import re
import time
import base64
import requests
from io import BytesIO
from PIL import Image
from googleapiclient.discovery import build
from google.oauth2.service_account import Credentials

# ============================================================
#  CONFIG — FILL IN YOUR KEYS HERE
# ============================================================

GOOGLE_MAPS_API_KEY   = "AIzaSyAn6RDxQU8tGuCS9m2Lq4ZTFpHbEWnZBLk"
OPENAI_API_KEY        = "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"
GOOGLE_SHEET_ID       = "17z3-4ulTQTK6cEleR7vD0YjzbInhD51pu5PvpZrXh80"
CREDENTIALS_JSON_PATH = "credentials.json"
HOUSES_EACH_SIDE      = 10

# ============================================================

SCOPES = ["https://www.googleapis.com/auth/spreadsheets"]


def parse_address(full_address):
    parts        = [p.strip() for p in full_address.split(",")]
    house_street = parts[0] if len(parts) > 0 else ""
    city         = parts[1] if len(parts) > 1 else ""
    state_zip    = parts[2] if len(parts) > 2 else ""
    country      = parts[3] if len(parts) > 3 else "USA"
    tokens       = state_zip.strip().split()
    state        = tokens[0] if tokens else ""
    zip_code     = tokens[1] if len(tokens) > 1 else ""
    match        = re.match(r"^(\d+)\s+(.*)", house_street)
    house_num    = match.group(1) if match else ""
    street       = match.group(2) if match else house_street
    return {
        "full": full_address, "house_street": house_street,
        "house_num": house_num, "street": street,
        "city": city, "state": state, "zip": zip_code,
        "country": country.strip(),
    }


def generate_nearby_addresses(seed):
    p        = parse_address(seed)
    base_num = int(p["house_num"]) if p["house_num"].isdigit() else 0
    suffix   = f", {p['city']}, {p['state']} {p['zip']}, {p['country']}"
    addresses = []
    for i in range(-HOUSES_EACH_SIDE, HOUSES_EACH_SIDE + 1):
        num = base_num + i * 2
        if num > 0:
            addresses.append(f"{num} {p['street']}{suffix}")
    addresses.sort(key=lambda a: int(re.match(r"^(\d+)", a).group(1)))
    return addresses


def get_satellite_image(address):
    """Download satellite image at maximum zoom"""
    url = "https://maps.googleapis.com/maps/api/staticmap"
    params = {
        "center":  address,
        "zoom":    "21",
        "size":    "640x640",
        "maptype": "satellite",
        "scale":   "2",
        "key":     GOOGLE_MAPS_API_KEY,
    }
    try:
        resp = requests.get(url, params=params, timeout=15)
        content_type = resp.headers.get("Content-Type", "")
        if resp.status_code == 200 and "image" in content_type:
            print(f"     📡 Image downloaded ({len(resp.content):,} bytes)")
            return resp.content
        else:
            print(f"     ⚠️  Maps error {resp.status_code}: {resp.text[:100]}")
            return None
    except Exception as e:
        print(f"     ⚠️  Image failed: {e}")
        return None


def get_maps_link(address):
    encoded = requests.utils.quote(address)
    return f"https://www.google.com/maps/search/?api=1&query={encoded}"


def analyze_roof_openai(address, image_bytes):
    """Analyze roof using OpenAI GPT-4 Vision"""

    # Convert to JPEG base64
    img = Image.open(BytesIO(image_bytes)).convert("RGB")
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=95)
    img_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    prompt = """This is a satellite aerial image of house rooftops.

Solar panels are dark blue or black rectangular panels arranged in neat rows/grids on rooftops.

Look at the rooftop carefully and reply with ONLY one of these exact phrases:
Empty Roof - No Solar
Partial Solar - Space Available
Full Solar Coverage
Unable to Determine

Reply with ONLY that phrase. Nothing else."""

    headers = {
        "Authorization": f"Bearer {OPENAI_API_KEY}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": "gpt-4o-mini",
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{img_b64}",
                            "detail": "high"
                        }
                    },
                    {
                        "type": "text",
                        "text": prompt
                    }
                ]
            }
        ],
        "max_tokens": 20,
        "temperature": 0.0
    }

    try:
        resp = requests.post(
            "https://api.openai.com/v1/chat/completions",
            headers=headers,
            json=payload,
            timeout=30
        )
        data = resp.json()

        if resp.status_code == 429:
            print(f"     ⏳ Rate limit - waiting 30s...")
            time.sleep(30)
            resp = requests.post(
                "https://api.openai.com/v1/chat/completions",
                headers=headers,
                json=payload,
                timeout=30
            )
            data = resp.json()

        if resp.status_code != 200:
            print(f"     ⚠️  OpenAI error: {data.get('error', {}).get('message', '')[:100]}")
            return "Unable to Determine"

        result = data["choices"][0]["message"]["content"].strip()
        print(f"     🤖 GPT-4: '{result}'")

        r = result.lower()
        if "empty" in r or "no solar" in r:
            return "Empty Roof - No Solar"
        elif "partial" in r or "space" in r:
            return "Partial Solar - Space Available"
        elif "full" in r:
            return "Full Solar Coverage"
        else:
            return "Unable to Determine"

    except Exception as e:
        print(f"     ⚠️  OpenAI error: {e}")
        return "Unable to Determine"


def test_openai():
    """Test if OpenAI API key is working"""
    print("\n  Testing OpenAI API connection...")
    headers = {
        "Authorization": f"Bearer {OPENAI_API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "Reply with one word: WORKING"}],
        "max_tokens": 10
    }
    try:
        resp = requests.post(
            "https://api.openai.com/v1/chat/completions",
            headers=headers,
            json=payload,
            timeout=15
        )
        data = resp.json()
        if resp.status_code == 200:
            result = data["choices"][0]["message"]["content"].strip()
            print(f"  ✅ OpenAI is working! Response: {result}\n")
            return True
        else:
            print(f"  ❌ OpenAI error: {data.get('error', {}).get('message', '')[:100]}\n")
            return False
    except Exception as e:
        print(f"  ❌ OpenAI connection failed: {e}\n")
        return False


def get_sheets_service():
    creds = Credentials.from_service_account_file(
        CREDENTIALS_JSON_PATH, scopes=SCOPES
    )
    return build("sheets", "v4", credentials=creds)


def write_header(service):
    header = [[
        "Complete Address", "House Number & Street Name",
        "City", "State", "Zip Code", "Country", "Link", "Solar Status",
    ]]
    result = service.spreadsheets().values().get(
        spreadsheetId=GOOGLE_SHEET_ID, range="Sheet1!A1"
    ).execute()
    if not result.get("values"):
        service.spreadsheets().values().update(
            spreadsheetId=GOOGLE_SHEET_ID,
            range="Sheet1!A1",
            valueInputOption="RAW",
            body={"values": header},
        ).execute()
        print("  Header row written\n")


def already_in_sheet(service, address):
    result = service.spreadsheets().values().get(
        spreadsheetId=GOOGLE_SHEET_ID, range="Sheet1!A:A"
    ).execute()
    existing = [r[0] for r in result.get("values", []) if r]
    return address in existing


def write_row(service, address, solar_status):
    p    = parse_address(address)
    link = get_maps_link(address)
    row  = [[
        p["full"],
        f"{p['house_num']} {p['street']}",
        p["city"], p["state"], p["zip"], p["country"],
        link, solar_status,
    ]]
    service.spreadsheets().values().append(
        spreadsheetId=GOOGLE_SHEET_ID,
        range="Sheet1!A1",
        valueInputOption="RAW",
        insertDataOption="INSERT_ROWS",
        body={"values": row},
    ).execute()


def run(seed_address):
    print(f"\n{'='*60}")
    print(f"  Solar Roof Intelligence - EM Services")
    print(f"  Powered by OpenAI GPT-4 Vision")
    print(f"{'='*60}")
    print(f"  Seed: {seed_address}")

    # Test OpenAI first
    if not test_openai():
        print("  ❌ OpenAI API not working. Please check your OPENAI_API_KEY.")
        return

    addresses = generate_nearby_addresses(seed_address)
    print(f"  Generated {len(addresses)} addresses\n")

    print("  Connecting to Google Sheets...")
    sheets = get_sheets_service()
    write_header(sheets)

    results = {"empty": 0, "partial": 0, "full": 0, "unknown": 0}

    for i, address in enumerate(addresses, 1):
        print(f"\n[{i:02d}/{len(addresses)}] {address}")

        if already_in_sheet(sheets, address):
            print("       Skipping - already in sheet")
            continue

        img_bytes = get_satellite_image(address)

        if not img_bytes:
            status = "Unable to Determine"
        else:
            status = analyze_roof_openai(address, img_bytes)

        emoji = {
            "Empty Roof - No Solar":          "🟢",
            "Partial Solar - Space Available": "🟡",
            "Full Solar Coverage":             "🔴",
            "Unable to Determine":             "⚪",
        }.get(status, "⚪")

        print(f"       {emoji} RESULT: {status}")

        if "Empty"   in status: results["empty"]   += 1
        elif "Partial" in status: results["partial"] += 1
        elif "Full"  in status: results["full"]    += 1
        else:                    results["unknown"] += 1

        write_row(sheets, address, status)
        print(f"       ✅ Written to sheet!")

        if i < len(addresses):
            print(f"       ⏳ Waiting 3s...")
            time.sleep(3)

    print(f"\n{'='*60}")
    print(f"  COMPLETE!")
    print(f"  🟢 Empty Roof (best leads) : {results['empty']}")
    print(f"  🟡 Partial Solar           : {results['partial']}")
    print(f"  🔴 Full Coverage           : {results['full']}")
    print(f"  ⚪ Unable to Determine     : {results['unknown']}")
    print(f"{'='*60}")
    print(f"  Sheet: https://docs.google.com/spreadsheets/d/{GOOGLE_SHEET_ID}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    print("\nSolar Roof Intelligence - OpenAI Edition")
    print("-----------------------------------------")
    addr = input("Enter seed address: ").strip()
    if not addr:
        addr = "2218 Cedar Ave, Las Vegas, NV 89101, USA"
        print(f"Using default: {addr}")
    run(addr)
