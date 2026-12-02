"""python telecharger.py : récupère le banc hydraulique (UCI 447, CC BY 4.0, 73 Mo) dans data/."""
import http.client, io, time, zipfile
from pathlib import Path
from urllib.request import Request, urlopen

URL = "https://archive.ics.uci.edu/static/public/447/condition+monitoring+of+hydraulic+systems.zip"


def main(essais=6):
    out = Path(__file__).parent / "data"
    out.mkdir(exist_ok=True)
    for i in range(essais):
        try:
            b = urlopen(Request(URL, headers={"User-Agent": "python"}), timeout=600).read()
            zipfile.ZipFile(io.BytesIO(b)).testzip()
            (out / "hydraulic.zip").write_bytes(b)
            return print("OK", len(b), "octets")
        except (OSError, http.client.HTTPException, zipfile.BadZipFile):
            if i == essais - 1:
                raise
            time.sleep(3 * (i + 1))


if __name__ == "__main__":
    main()
