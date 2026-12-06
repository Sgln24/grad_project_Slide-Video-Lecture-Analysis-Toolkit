import os
import unittest
from unittest.mock import patch

import resource_finder


class ResourceFinderGroqTests(unittest.TestCase):
    def test_groq_is_not_called_without_consent(self):
        validator = lambda value: value if isinstance(value, dict) else None
        notices = []
        with patch.object(resource_finder, "_groq", return_value={"topic": "test"}) as groq, \
                patch.dict(os.environ, {"TUTOR_LOCAL_ONLY": "false"}, clear=False):
            result = resource_finder.ask_llm(
                "system", "prompt", validator, allow_cloud=False, notices=notices, what="document text"
            )

        groq.assert_not_called()
        self.assertEqual(result, (None, None))
        self.assertEqual(notices, [])

    def test_groq_is_called_with_consent(self):
        validator = lambda value: value if isinstance(value, dict) else None
        notices = []
        with patch.object(resource_finder, "_groq", return_value={"topic": "test"}) as groq, \
                patch.object(resource_finder, "OpenAI", object()), \
                patch.dict(os.environ, {"TUTOR_LOCAL_ONLY": "false", "GROQ_API_KEY": "test-key"}, clear=False):
            result = resource_finder.ask_llm(
                "system", "prompt", validator, allow_cloud=True, notices=notices, what="document text"
            )

        groq.assert_called_once_with("system", "prompt")
        self.assertEqual(result, ({"topic": "test"}, "groq"))
        self.assertIn("sent to Groq", notices[0])


if __name__ == "__main__":
    unittest.main()
