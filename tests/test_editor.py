import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from gemini_support import GeminiError, friendly_error, parse_json_object, retry_call, uploaded_videos, validate_profile, wait_file
from edit_plan_support import validated_edit_plan
from video_engine import VideoError, check_tools, probe_video, render_video, validate_plan


def plan(*segments):
    return {"edit_summary": "Test", "segments": list(segments)}


def segment(start=0, end=1, speed=1, zoom=1):
    return {"start": start, "end": end, "speed": speed, "zoom_factor": zoom}


class ValidationTests(unittest.TestCase):
    def test_valid_plan(self):
        result = validate_plan(plan(segment(0, 2, 1.5, 1.2)), 5)
        self.assertEqual(result["segments"][0]["speed"], 1.5)

    def test_invalid_plans(self):
        for value in (None, [], plan(), plan(segment(-1, 1)), plan(segment(2, 1)), plan(segment(0, 9)),
                      plan(segment(0, 1, 0)), plan(segment(0, 1, 1, 4)), plan(segment(0, float("nan"))),
                      plan(segment(True, 1)), plan(segment(0, "1")), plan(segment(0, 0.01))):
            with self.subTest(value=value), self.assertRaises(VideoError):
                validate_plan(value, 5)

    def test_json_object_and_fences(self):
        self.assertEqual(parse_json_object('```json\n{"ok": true}\n```'), {"ok": True})
        for bad in ("", "[]", "invalid", "true"):
            with self.assertRaises(GeminiError):
                parse_json_object(bad)

    def test_profile_validation(self):
        p = dict(style_name="Test", pacing_summary="Hızlı", silence_handling="Kes", energy_and_tone="Dinamik",
                 default_command_bias="Hızlı kes", target_clip_duration_sec=3, editing_rules=["Kes"])
        self.assertEqual(validate_profile(p), p)
        for bad in (dict(p, target_clip_duration_sec=float("inf")), dict(p, editing_rules=[]), dict(p, style_name=5)):
            with self.assertRaises(GeminiError):
                validate_profile(bad)

    def test_missing_tools(self):
        with patch("video_engine.shutil.which", return_value=None), self.assertRaises(VideoError):
            check_tools()


class PlanRepairTests(unittest.TestCase):
    def test_small_boundary_rounding_uses_no_extra_api(self):
        notice = Mock()
        generate = Mock(return_value=json.dumps(plan(segment(950, 954))))
        result = validated_edit_plan(generate, "Original command", 953.24, notice)
        self.assertEqual(result["segments"][0]["end"], 953.24)
        generate.assert_called_once_with("Original command")
        notice.assert_called_once()

    def test_large_invalid_range_gets_corrected_once(self):
        generate = Mock(side_effect=[json.dumps(plan(segment(0, 5), segment(950, 1553))),
                                     json.dumps(plan(segment(0, 5), segment(950, 953)))])
        result = validated_edit_plan(generate, "Preserve the style", 953.24)
        self.assertEqual(result["segments"][1]["end"], 953)
        self.assertEqual(generate.call_count, 2)
        prompt = generate.call_args.args[0]
        self.assertIn("953.240000", prompt)
        self.assertIn("Preserve the style", prompt)
        self.assertIn("1553", prompt)

    def test_invalid_json_is_replanned_once(self):
        generate = Mock(side_effect=["not json", json.dumps(plan(segment(0, 5)))])
        self.assertEqual(validated_edit_plan(generate, "p", 10)["segments"][0]["end"], 5)
        self.assertEqual(generate.call_count, 2)

    def test_second_invalid_response_fails_without_render(self):
        generate = Mock(return_value=json.dumps(plan(segment(12, 20))))
        with self.assertRaisesRegex(GeminiError, "ikinci denemede"):
            validated_edit_plan(generate, "p", 10)
        self.assertEqual(generate.call_count, 2)

    def test_api_error_not_replanned(self):
        generate = Mock(side_effect=APIError(429))
        with self.assertRaises(APIError):
            validated_edit_plan(generate, "p", 10)
        self.assertEqual(generate.call_count, 1)


class APIError(Exception):
    def __init__(self, code):
        self.code = code
        super().__init__("private error body with confidential information")


class GeminiLifecycleTests(unittest.TestCase):
    def test_transient_retry(self):
        action = Mock(side_effect=[APIError(503), APIError(500), "success"])
        sleep = Mock()
        self.assertEqual(retry_call(action, sleep=sleep), "success")
        self.assertEqual(action.call_count, 3)
        self.assertEqual(sleep.call_count, 2)

    def test_quota_not_repeated_and_key_safe(self):
        action = Mock(side_effect=APIError(429))
        with self.assertRaises(APIError):
            retry_call(action, sleep=Mock())
        self.assertEqual(action.call_count, 1)
        self.assertNotIn("confidential", friendly_error(APIError(429)))

    def test_processing_to_active(self):
        client = Mock()
        active = SimpleNamespace(name="files/ok", state="ACTIVE")
        client.files.get.return_value = active
        self.assertIs(wait_file(client, SimpleNamespace(name="files/ok", state="PROCESSING"), sleep=Mock()), active)

    def test_failed_and_deadline(self):
        client = Mock()
        with self.assertRaises(GeminiError):
            wait_file(client, SimpleNamespace(state="FAILED"))
        clock = Mock(side_effect=[0, 0, 2])
        with self.assertRaisesRegex(GeminiError, "zamanında"):
            wait_file(client, SimpleNamespace(name="files/wait", state="PROCESSING"), timeout=1, sleep=Mock(), clock=clock)

    def test_cleanup_partial_batch(self):
        client = Mock()
        client.files.upload.side_effect = [SimpleNamespace(name="files/ok", state="ACTIVE"),
                                           SimpleNamespace(name="files/bad", state="FAILED")]
        with self.assertRaises(GeminiError):
            with uploaded_videos(client, [(Path("one.mp4"), "video/mp4"), (Path("two.mp4"), "video/mp4")]):
                self.fail("Failed file must not be passed to analysis")
        self.assertEqual([call.kwargs["name"] for call in client.files.delete.call_args_list], ["files/ok", "files/bad"])

    def test_cleanup_after_generation_exception(self):
        client = Mock()
        client.files.upload.return_value = SimpleNamespace(name="files/ok", state="ACTIVE")
        with self.assertRaisesRegex(RuntimeError, "generate failed"):
            with uploaded_videos(client, [(Path("one.mp4"), "video/mp4")]):
                raise RuntimeError("generate failed")
        client.files.delete.assert_called_once_with(name="files/ok")


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg not installed")
class RenderTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def make_video(self, audio, size="320x240", rate=25):
        source = self.root / "source.mp4"
        cmd = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=size={size}:rate={rate}"]
        if audio:
            cmd += ["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100", "-c:a", "aac"]
        cmd += ["-t", "5", "-c:v", "libx264", "-threads", "2", str(source)]
        subprocess.run(cmd, check=True, timeout=30)
        return source

    def frame_sizes(self, output):
        data = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
                                                    "-show_frames", "-show_entries", "frame=width,height",
                                                    "-of", "json", str(output)], text=True))
        return {(f["width"], f["height"]) for f in data["frames"]}

    def test_zoom_speed_and_audio(self):
        source = self.make_video(True)
        output = self.root / "result.mp4"
        edit = plan(segment(0, 1.5), segment(2, 4, 2, 1.25), segment(4, 5, 0.75, 1.1))
        info = render_video(source, output, edit, timeout=20)
        self.assertTrue(info.has_audio)
        self.assertEqual(self.frame_sizes(output), {(320, 240)})
        self.assertAlmostEqual(info.duration, 1.5 + 1 + 1 / 0.75, delta=0.3)
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(output), "-f", "null", "-"], check=True, timeout=30)

    def test_audio_shorter_than_video_terminates(self):
        source = self.root / "short_audio.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=25",
                        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100:duration=1.25",
                        "-t", "4", "-c:v", "libx264", "-threads", "2", "-c:a", "aac", str(source)],
                       check=True, timeout=30)
        output = self.root / "padded.mp4"
        info = render_video(source, output, plan(segment(0, 4, 2, 1.2)), timeout=20)
        self.assertTrue(info.has_audio)
        audio = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "a:0",
                                                     "-show_entries", "stream=duration", "-of", "json", str(output)], text=True))
        self.assertAlmostEqual(float(audio["streams"][0]["duration"]), 2, delta=0.15)
        self.assertAlmostEqual(info.duration, 2, delta=0.15)
        # A valid audio stream alone is not enough: audible input must survive
        # and only the missing tail should be silent.
        import array
        samples = array.array("h")
        samples.frombytes(subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(output),
                                                    "-map", "0:a:0", "-f", "s16le", "-"]))
        self.assertGreater(max(abs(v) for v in samples[:24000]), 100)
        self.assertLess(max(abs(v) for v in samples[-24000:]), 100)

        late = self.root / "after_audio.mp4"
        late_info = render_video(source, late, plan(segment(2, 4, 2, 1.2)), timeout=20)
        self.assertTrue(late_info.has_audio)
        self.assertAlmostEqual(late_info.duration, 1, delta=0.15)

    def test_silent_portrait_video(self):
        source = self.make_video(False, "240x320")
        output = self.root / "result.mp4"
        result = render_video(source, output, plan(segment(0, 2, 1.5, 1.2), segment(2, 3)))
        self.assertFalse(result.has_audio)
        self.assertEqual(self.frame_sizes(output), {(240, 320)})
        self.assertAlmostEqual(result.duration, 2/1.5 + 1, delta=0.3)

    def test_invalid_input_no_output(self):
        source = self.root / "broken.mp4"
        source.write_bytes(b"broken")
        output = self.root / "result.mp4"
        with self.assertRaises(VideoError):
            render_video(source, output, plan(segment()))
        self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
