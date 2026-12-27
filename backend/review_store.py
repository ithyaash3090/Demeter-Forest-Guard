"""Private Vercel Blob persistence for the small shared demo database."""

import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx


class Conflict(Exception):
    """A concurrent reviewer replaced the snapshot first."""


class ReviewStore:
    def __init__(self, client: httpx.AsyncClient):
        token = os.environ["BLOB_READ_WRITE_TOKEN"]
        match = re.match(r"vercel_blob_rw_([A-Za-z0-9]+)_", token)
        if not match:
            raise ValueError("Expected a store-scoped Vercel Blob token")
        self.client = client
        self.url = f"https://{match[1].lower()}.private.blob.vercel-storage.com/review.sqlite3"
        self.auth = {"Authorization": f"Bearer {token}"}

    async def read(self) -> tuple[bytes, str]:
        response = await self.client.get(self.url, params={"cache": "0"}, headers=self.auth)
        response.raise_for_status()
        etag = response.headers.get("etag")
        if not etag or not response.content.startswith(b"SQLite format 3\x00"):
            raise ValueError("Invalid database snapshot")
        return response.content, etag

    async def write(self, data: bytes, *, etag: str | None) -> None:
        # Vercel Blob API v13. Only the offline initializer may create a new file.
        headers = {
            **self.auth,
            "x-api-version": "13",
            "x-vercel-blob-access": "private",
            "x-content-type": "application/vnd.sqlite3",
            "x-add-random-suffix": "0",
            "x-allow-overwrite": "1" if etag else "0",
        }
        if etag:
            headers["x-if-match"] = etag
        response = await self.client.put(
            "https://vercel.com/api/blob/", params={"pathname": "review.sqlite3"},
            headers=headers, content=data,
        )
        if response.status_code in (409, 412):
            raise Conflict
        response.raise_for_status()


async def initialize() -> None:
    from backend.db import get_connection, init_db, seed_default_cases

    with TemporaryDirectory() as folder:
        path = init_db(Path(folder) / "review.sqlite3")
        with get_connection(path) as db:
            seed_default_cases(db)
        async with httpx.AsyncClient(timeout=30) as client:
            store = ReviewStore(client)
            await store.write(path.read_bytes(), etag=None)
            data, _ = await store.read()
            if data != path.read_bytes():
                raise RuntimeError("Seed verification failed")
            print(f"Verified {len(data)} SQLite bytes in private storage.")


if __name__ == "__main__":
    import asyncio

    asyncio.run(initialize())
