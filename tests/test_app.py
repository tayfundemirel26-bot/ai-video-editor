import importlib.util
import unittest
from pathlib import Path

try:
    dependencies = bool(importlib.util.find_spec("streamlit") and importlib.util.find_spec("google.genai"))
except ModuleNotFoundError:
    dependencies = False


@unittest.skipUnless(dependencies, "Streamlit and Google GenAI not installed")
class AppSmokeTests(unittest.TestCase):
    def test_start_without_api_key(self):
        from streamlit.testing.v1 import AppTest
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=20).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.tabs), 2)
