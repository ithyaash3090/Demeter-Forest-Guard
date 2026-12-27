import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from imagery.freeze import MANIFEST, SITES, check_case, digest, freeze, install, inventory, unique_names, verify


class FreezeTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.root = self.base / "cases"
        self.root.mkdir()
        self.catalog = self.root / "catalog.json"
        self.catalog.write_text(json.dumps(dict.fromkeys(SITES)))
        (self.root / "index.html").write_text("offline")
        for site in SITES:
            folder = self.root / site
            folder.mkdir()
            (folder / "image.png").write_bytes(site.encode())
        self.asset = folder / "image.png"
        stub = patch("imagery.freeze.check_case",
                     side_effect=lambda path, item: {"image.png": digest(path / "image.png")})
        stub.start()
        self.addCleanup(stub.stop)

    def test_deterministic_and_externally_pinned(self):
        first, pin = freeze(self.root, self.base / "first")
        second, other = freeze(self.root, self.base / "second")
        self.assertEqual(first.name, second.name)
        self.assertEqual(pin, other)
        self.assertEqual(verify(first, pin), inventory(self.root))
        with self.assertRaisesRegex(ValueError, "supplied"):
            verify(first, "0" * 64)

    def test_install_round_trip_and_no_overwrite(self):
        archive, pin = freeze(self.root, self.base / "release")
        dest = self.base / "installed"
        self.assertEqual(install(archive, pin, dest), dest / "index.html")
        self.assertEqual(inventory(dest), inventory(self.root))
        with self.assertRaisesRegex(ValueError, "new destination"):
            install(archive, pin, dest)

    def test_failed_install_never_exposes_partial_files(self):
        archive, pin = freeze(self.root, self.base / "release")
        dest = self.base / "installed"
        with self.assertRaisesRegex(ValueError, "supplied"):
            install(archive, "0" * 64, dest)
        with patch("imagery.freeze.copyfileobj", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                install(archive, pin, dest)
        with patch("imagery.freeze.inventory", return_value={}):
            with self.assertRaisesRegex(ValueError, "inventory"):
                install(archive, pin, dest)
        self.assertFalse(dest.exists())

    def test_changed_asset_changes_version(self):
        first, _ = freeze(self.root, self.base / "first")
        self.asset.write_bytes(b"different")
        second, _ = freeze(self.root, self.base / "second")
        self.assertNotEqual(first.name, second.name)

    def test_repacked_archive_detects_internal_corruption_and_extras(self):
        original, _ = freeze(self.root, self.base / "first")
        for extra, message in ((False, "Corrupt"), (True, "file list")):
            target = self.base / "changed.zip"
            with ZipFile(original) as src, ZipFile(target, "w") as dst:
                for name in src.namelist():
                    content = src.read(name)
                    if not extra and name == "index.html":
                        content += b"!"
                    dst.writestr(name, content)
                if extra:
                    dst.writestr("unexpected", b"!")
            with self.assertRaisesRegex(ValueError, message):
                verify(target, digest(target))

    def test_unsafe_and_duplicate_paths(self):
        for name in ("../x", "/x", "a//b", "C:/x", "A.PNG", "a.png"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                unique_names(["a.png", name])

    def test_incomplete_or_unlisted_input(self):
        (self.root / MANIFEST).write_text("{}")
        with self.assertRaisesRegex(ValueError, "unlisted"):
            inventory(self.root)
        self.catalog.write_text("{}")
        with self.assertRaisesRegex(ValueError, "catalog"):
            inventory(self.root)

    def test_redirected_catalog(self):
        with self.assertRaisesRegex(ValueError, "catalog path"):
            check_case(self.asset.parent, {"manifest": "../case.json"})

    def test_preserves_existing_directories_and_fails_atomically(self):
        for dest in (self.base, self.root / "nested"):
            with self.assertRaises(ValueError):
                freeze(self.root, dest)
        with patch("imagery.freeze.verify", side_effect=ValueError("failed verification")):
            with self.assertRaisesRegex(ValueError, "verification"):
                freeze(self.root, self.base / "release")
        self.assertFalse((self.base / "release").exists())
