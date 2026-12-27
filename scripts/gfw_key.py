"""Interactive Global Forest Watch key setup. Run privately in a terminal."""

import os
from getpass import getpass
from pathlib import Path

import requests

API = "https://data-api.globalforestwatch.org/auth"
DEST = Path.home() / ".demeter" / "gfw.env"


def setup():
    if DEST.exists():
        raise SystemExit("Local GFW configuration already exists. No changes made.")
    email = input("GFW account email: ").strip()
    with requests.Session() as session:
        token = session.post(
            API + "/token",
            data={"username": email, "password": getpass("GFW password (hidden): ")},
            timeout=40,
            allow_redirects=False,
        )
        if token.status_code != 200:
            raise SystemExit(
                f"Sign-in failed ({token.status_code}). Check activation and credentials."
            )
        obj = token.json()
        bearer = obj.get("access_token") or obj.get("data", {}).get("access_token")
        if not bearer:
            raise SystemExit("No access token returned.")
        session.headers["Authorization"] = "Bearer " + bearer
        resp = session.post(
            API + "/apikey",
            json={
                "alias": "Demeter local forest review",
                "organization": "Demeter Forest Guard",
                "email": email,
                "domains": ["localhost"],
            },
            timeout=40,
            allow_redirects=False,
        )
        if resp.status_code not in (200, 201):
            raise SystemExit(f"Key creation failed ({resp.status_code}).")
        result = resp.json()
        data = result.get("data", result)
        key = data if isinstance(data, str) else data.get("api_key") or data.get("key")
        if not key or not isinstance(key, str) or not key.isprintable():
            raise SystemExit(
                "Check the GFW key dashboard. Response format not recognized."
            )
        DEST.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with os.fdopen(
            os.open(DEST, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w"
        ) as out:
            out.write("GFW_API_KEY=" + key + "\n")
        print("Saved to", DEST)


if __name__ == "__main__":
    setup()
