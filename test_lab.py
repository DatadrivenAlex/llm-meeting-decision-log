import json
import unittest
from pathlib import Path
from unittest.mock import patch
from lab import validate, request_model

ROOT = Path(__file__).parent / "examples"
SOURCE = json.loads((ROOT / "input.json").read_text())
VALID = json.loads((ROOT / "response.json").read_text())

class ValidationTests(unittest.TestCase):
    def test_accept_and_reject(self):
        self.assertEqual(validate(SOURCE, VALID)[0]["source_text"], SOURCE["lines"][0])
        with self.assertRaises(ValueError): validate(SOURCE, {"items":[{"line":7,"kind":"action"}]})
        with self.assertRaises(ValueError): validate(SOURCE, {"items":VALID["items"] * 2})

    def test_model_transport(self):
        with patch("lab.urllib.request.build_opener") as opener:
            manager = opener.return_value.open.return_value
            manager.__enter__.return_value.read.return_value = json.dumps(
                {"choices":[{"message":{"content":json.dumps({"1":"decision","2":"skip","3":"action"})}}]}).encode()
            result = request_model("http://127.0.0.1:11434/v1/chat/completions", "local-test", SOURCE)
            self.assertEqual(result, VALID)
            request = opener.return_value.open.call_args.args[0]
            body = json.loads(request.data)
            self.assertEqual(body["model"], "local-test")
            self.assertEqual(json.loads(body["messages"][1]["content"]), {"transcript":[{"line":i,"text":text} for i,text in enumerate(SOURCE["lines"], 1)]})

    def test_truncated_generation(self):
        with patch("lab.urllib.request.build_opener") as opener:
            manager = opener.return_value.open.return_value
            manager.__enter__.return_value.read.return_value = b'{"choices":[{"finish_reason":"length"}]}'
            with self.assertRaisesRegex(ValueError, "truncated"):
                request_model("http://127.0.0.1:11434/v1/chat/completions", "local-test", SOURCE)
