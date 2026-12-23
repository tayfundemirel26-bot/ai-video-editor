import importlib.util
import unittest
import sys
from types import ModuleType
from unittest.mock import patch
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


    def test_start_with_cached_phase1_gemini_module(self):
        """Streamlit re-runs app.py while imported support modules may stay cached."""
        import gemini_support
        from streamlit.testing.v1 import AppTest

        cached = ModuleType("gemini_support")
        # Only the interface present before the plan-repair update.
        for name in ("GeminiError", "friendly_error", "parse_json_object", "retry_call",
                     "uploaded_videos", "validate_profile"):
            setattr(cached, name, getattr(gemini_support, name))
        self.assertFalse(hasattr(cached, "validated_edit_plan"))
        # Force the new planner module to import against that older interface.
        with patch.dict(sys.modules, {"gemini_support": cached}):
            sys.modules.pop("edit_plan_support", None)
            app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"),
                                    default_timeout=20).run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.tabs), 2)
