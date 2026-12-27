import unittest
from io import BytesIO
from pathlib import Path

from PIL import Image

from scripts.imagery_rehearsal import difference, run


def png(size=(160, 160), colour=40):
    stream = BytesIO()
    Image.new("RGB", size, (colour, 30, 5)).save(stream, "PNG")
    return stream.getvalue()


class HeatmapTests(unittest.TestCase):
    def test_decoded_difference(self):
        result = difference(png(), png(colour=52))
        self.assertEqual(result, dict(visible=25600, pixels=25600, peak=12))

    def test_weak_or_invisible_overlay(self):
        for colour in (40, 51):
            with self.assertRaisesRegex(ValueError, "contrast"):
                difference(png(), png(colour=colour))

    def test_reject_shifted_size_or_tiny_display(self):
        for size in ((159, 160), (20, 20)):
            with self.assertRaisesRegex(ValueError, "size"):
                difference(png(), png(size))
        with self.assertRaisesRegex(ValueError, "small"):
            difference(png((16, 16)), png((16, 16), 200))

    def test_no_credential_prompt_for_another_host(self):
        with self.assertRaisesRegex(ValueError, "restricted"):
            run("https://example.org", Path("."), login=True)
