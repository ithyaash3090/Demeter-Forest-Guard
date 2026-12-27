import unittest
from io import BytesIO
from unittest.mock import patch

from PIL import Image

from scripts.external_imagery import CREDIT, NoRedirect, credit_bundle, pixels


class AccessTests(unittest.TestCase):
    def test_match_decoded_values_across_compression_levels(self):
        hashes = []
        for level in (0, 9):
            stream = BytesIO()
            Image.new("RGBA", (256, 256), (124, 66, 37, 185)).save(stream, "PNG", compress_level=level)
            hashes.append(pixels(stream.getvalue(), 256))
        self.assertEqual(*hashes)
        with self.assertRaises(ValueError):
            pixels(stream.getvalue(), 512)

    def test_ignore_foreign_or_parent_script_paths(self):
        with patch("scripts.external_imagery.fetch", return_value=(
                b'<script src="https://example.org/foreign.js"><script src="/assets/../private.js">')) as fetch:
            with self.assertRaisesRegex(ValueError, "attribution"):
                credit_bundle()
            self.assertEqual(fetch.call_count, 1)

    def test_credit_required_in_published_module(self):
        for data in (CREDIT.encode(), b"unrelated"):
            with patch("scripts.external_imagery.fetch", side_effect=[
                    b'<script type="module" src="/assets/index-A_1.js">', data]):
                if data == CREDIT.encode():
                    self.assertEqual(len(credit_bundle()), 64)
                else:
                    with self.assertRaises(ValueError):
                        credit_bundle()

    def test_no_sign_in_redirects(self):
        with self.assertRaisesRegex(ValueError, "redirect"):
            NoRedirect().redirect_request()
