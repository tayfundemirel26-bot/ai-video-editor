import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from interview_layout_v2 import (FRAME_BYTES, SAMPLE_HEIGHT, SAMPLE_WIDTH, split_frame,
    scan_split_ranges, portrait_interview, map_captions, validate_style_profile, _write_ass)
from video_engine import probe_video

def profile():
    return dict(style_name="Röportaj", pacing_summary="Doğal", silence_handling="Kısa",
        energy_and_tone="Sohbet", default_command_bias="Konuşmayı koru",
        target_clip_duration_sec=5, editing_rules=["Konuşmayı kesme"])

def synthetic_frame(split):
    # Two real colored panels against the recognized blue broadcast frame.
    blue, left, right = bytes((4,10,85)), bytes((180,140,95)), bytes((170,170,150))
    data = bytearray(blue * (SAMPLE_WIDTH * SAMPLE_HEIGHT))
    if split:
        for y in range(24,134):
            i = (y*SAMPLE_WIDTH+17)*3
            data[i:i+141*3] = left*141
            i = (y*SAMPLE_WIDTH+162)*3
            data[i:i+141*3] = right*141
    return bytes(data)

class LayoutTests(unittest.TestCase):
    def test_profile_backward_compatible_and_visual_rules_preserved(self):
        p=profile()
        self.assertEqual(validate_style_profile(p),p)
        p["presentation"]={"layout":"stacked_interview","center_captions":True,
                            "guest_on_top":True,"outro_observed":True}
        self.assertEqual(validate_style_profile(p),p)

    def test_reject_blank_and_single_view(self):
        self.assertFalse(split_frame(bytes(FRAME_BYTES)))
        self.assertFalse(split_frame(synthetic_frame(False)))
        single = bytearray(synthetic_frame(True))
        for y in range(24,134):
            i=(y*SAMPLE_WIDTH+157)*3
            single[i:i+6*3]=bytes((140,140,140))*6
        self.assertFalse(split_frame(bytes(single)))
        self.assertTrue(split_frame(synthetic_frame(True)))

    def test_caption_source_to_output_time(self):
        plan={"segments":[{"start":10,"end":20,"speed":1},{"start":30,"end":40,"speed":2}]}
        raw={"captions":[{"start":11,"end":13,"text":"Bir ifade"},{"start":19,"end":21,"text":"Kesim dışı"},
                         {"start":32,"end":34,"text":"İkinci ifade"},{"start":-1,"end":2,"text":"Hatalı"}]}
        self.assertEqual(map_captions(json.dumps(raw),plan,50),[
            {"start":1.0,"end":3.0,"text":"Bir ifade"},{"start":11.0,"end":12.0,"text":"İkinci ifade"}])

    def test_ass_does_not_accept_override(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"caption.ass"
            _write_ass(p,[{"start":1,"end":2,"text":r"{\pos(0,0)} Merhaba"}],3)
            data=p.read_text()
            self.assertNotIn(r"{\pos",data)
            self.assertIn("Merhaba",data)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg unavailable")
    def test_real_portrait_with_audio_and_captions(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d)
            raw=d/"test.rgb"
            raw.write_bytes(synthetic_frame(True)*15)
            source=d/"input.mp4"
            subprocess.run(["ffmpeg","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24",
                            "-s","320x180","-r","5","-i",str(raw),"-f","lavfi","-i","sine=frequency=440",
                            "-t","3","-c:v","libx264","-pix_fmt","yuv420p","-c:a","aac",str(source)],check=True,timeout=30)
            self.assertTrue(scan_split_ranges(source,3))
            output=d/"out.mp4"
            result,seconds=portrait_interview(source,output,[{"start":.5,"end":1,"text":"Test"}])
            self.assertEqual((result.width,result.height),(720,1280))
            self.assertTrue(result.has_audio)
            self.assertGreater(seconds,2)
            self.assertAlmostEqual(result.duration,probe_video(source).duration,delta=.3)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg unavailable")
    def test_single_view_fallback_keeps_entire_picture(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d)
            source=d/"single.mp4"
            subprocess.run(["ffmpeg","-loglevel","error","-y","-f","lavfi","-i",
                            "color=c=red:s=320x180:r=25:d=1","-c:v","libx264","-pix_fmt","yuv420p",str(source)],
                           check=True,timeout=30)
            result,seconds=portrait_interview(source,d/"out.mp4")
            self.assertEqual(seconds,0)
            self.assertEqual((result.width,result.height),(720,1280))
            self.assertFalse(result.has_audio)
            self.assertAlmostEqual(result.duration,1,delta=.3)
