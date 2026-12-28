"""Offline checks for timing visible replies from both streaming APIs."""
import json
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch

bench = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools/bench-gpt-decode.py"))
visible_reply = bench["visible_reply"]


def sse(event):
    return b"data: " + json.dumps(event).encode() + b"\n"


class CodingStream(unittest.TestCase):
    def test_cfllm(self):
        details = dict(reasoning_tokens=12, accepted_prediction_tokens=3,
                       rejected_prediction_tokens=1, cached_tokens=0)
        usage = dict(completion_tokens=20, prompt_tokens_details=dict(cached_tokens=17),
                     completion_tokens_details=details)
        stream = [sse(dict(choices=[dict(delta=delta)])) for delta in
                  (dict(role="assistant"), dict(content=" "), dict(content="ok"))]
        stream.append(sse(dict(choices=[dict(delta={}, finish_reason="stop")])))
        stats = dict(choices=[], usage=usage, timings=dict(predicted_ms=800))
        done = b"data: [DONE]\n"
        with patch("time.monotonic", side_effect=[11.5]):
            text, row = visible_reply(stream + [sse(stats), done], False, 10)
        self.assertEqual(text, " ok")
        self.assertEqual((row["first_s"], row["reasoning"], row["decode_s"]), (1.5, 12, 0.8))
        with self.assertRaises(RuntimeError):
            visible_reply(stream + [sse(stats)], False, 0)
        details["cached_tokens"] = 1
        with self.assertRaisesRegex(RuntimeError, "replay"):
            visible_reply(stream + [sse(stats), done], False, 0)

    def test_ollama(self):
        events = [dict(message=dict(thinking="ignored")), dict(message=dict(content="answer")),
                  dict(done=True, done_reason="stop", eval_count=8, eval_duration=500000000)]
        with patch("time.monotonic", side_effect=[12.0]):
            text, row = visible_reply(map(json.dumps, events), True, 10)
        self.assertEqual((text, row["first_s"], row["decode_s"]), ("answer", 2, 0.5))
        with self.assertRaises(RuntimeError):
            visible_reply(map(json.dumps, events[::2]), True, 10)


if __name__ == "__main__":
    unittest.main()
