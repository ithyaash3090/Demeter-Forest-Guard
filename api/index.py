"""Same-origin, team-only review API for the Vercel demo."""

import hmac
import os
import re
import sqlite3
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import parse_qs

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import HTMLResponse, RedirectResponse

from backend.app import create_app
from backend.review_store import Conflict, ReviewStore

app = FastAPI(openapi_url=None)
COOKIE = "__Host-demeter"
TTL = 12 * 3600
PRIVATE = {"Cache-Control": "private, no-store"}
LOGIN = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Team sign-in · Demeter</title>
<style>body{background:#f3f6ee;color:#18342c;font:1rem system-ui;margin:12vh auto;
max-width:24rem;padding:1rem}form{background:white;padding:2rem;border-radius:1rem}
input,button{font:inherit;padding:.75rem;width:100%;box-sizing:border-box;
margin:.5rem 0;border:1px solid #658377;border-radius:.4rem}
button{background:#174e38;color:white;cursor:pointer}</style>
<form method="post"><strong>DEMETER / FOREST GUARD</strong><h1>Team sign-in</h1>
<p>Use simulated decisions only. Reviews are shared across the team.</p>
<label>Team key<input required name="key" type="password" autocomplete="current-password"></label>
<button>Open review desk</button></form></html>"""


def ticket(key: str, expires: int) -> str:
    signature = hmac.digest(key.encode(), f"review:{expires}".encode(), "sha256").hex()
    return f"{expires}.{signature}"


@app.api_route("/api/{path:path}", methods=["GET", "POST"])
async def review(request: Request, path: str) -> Response:
    key = os.getenv("DEMETER_TEAM_KEY", "").strip()
    if not key:
        return Response(status_code=503, headers=PRIVATE)
    post = request.method == "POST"
    if post and request.headers.get("origin") != f"https://{request.headers.get('host')}":
        return Response(status_code=403, headers=PRIVATE)
    if path == "login":
        if not post:
            return HTMLResponse(LOGIN, headers={**PRIVATE, "X-Frame-Options": "DENY"})
        supplied = parse_qs((await request.body()).decode(errors="replace")).get("key", [""])[0]
        if not hmac.compare_digest(supplied.encode(), key.encode()):
            return HTMLResponse(LOGIN.replace("<h1>Team sign-in", "<h1>Incorrect key"), 401, headers=PRIVATE)
        response = RedirectResponse("/", 303, headers=PRIVATE)
        response.set_cookie(COOKIE, ticket(key, int(time.time()) + TTL), max_age=TTL,
                            secure=True, httponly=True, samesite="lax")
        return response

    cookie = request.cookies.get(COOKIE, "")
    expires = int(cookie[:10]) if re.fullmatch(r"[0-9]{10}\.[a-f0-9]{64}", cookie) else 0
    if expires <= time.time() or not hmac.compare_digest(cookie, ticket(key, expires)):
        return Response(status_code=401, headers=PRIVATE)
    route = r"cases/[\w-]+/decision" if post else r"cases(?:/[\w-]+(?:/decisions|/export)?)?"
    if not re.fullmatch(route, path):
        return Response(status_code=404, headers=PRIVATE)

    try:
        async with httpx.AsyncClient(timeout=8) as client:
            store = ReviewStore(client)
            snapshot, etag = await store.read()
            with TemporaryDirectory() as folder:
                db = Path(folder) / "review.sqlite3"
                db.write_bytes(snapshot)
                inner = create_app(db_path=db, seed_on_startup=False)
                inner.state.db_initialized = True  # Never bootstrap over a missing or damaged store.
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=inner)) as api:
                    result = await api.request(
                        request.method, f"http://review/api/{path}", params=request.query_params,
                        content=await request.body(), headers={"Content-Type": "application/json"},
                    )
                if post and result.status_code == 201:
                    await store.write(db.read_bytes(), etag=etag)
    except Conflict:
        return Response(status_code=409, headers=PRIVATE)
    except (httpx.HTTPError, sqlite3.Error, OSError, KeyError, ValueError):
        return Response(status_code=503, headers=PRIVATE)
    headers = {k: v for k, v in result.headers.items() if k in ("content-type", "content-disposition")}
    return Response(result.content, result.status_code, headers={**headers, **PRIVATE})
