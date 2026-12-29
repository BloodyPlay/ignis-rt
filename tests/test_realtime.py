"""Regression tests for the real-time viewport without Blender or a GPU."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'blender' / 'ignis_rt'))
from realtime import Motion, display_size, sampling
from test_texture_bindings import load_engine


class ViewportTests(unittest.TestCase):
    def setUp(self):
        self.motion = Motion()
        identity = [float(i % 5 == 0) for i in range(16)]
        self.cam = dict(view=identity.copy(), proj=identity.copy())

    def step(self, t, frame=1, navigating=False, changed=False):
        return self.motion.update(t, self.cam, frame, navigating, changed, 0.25)

    def test_motion_hold_and_restore(self):
        self.assertEqual(self.step(0), (False, False))
        # A diagonal pan used to cancel out of the sum-based camera check.
        self.cam["view"][12:14] = [1, -1]
        self.assertEqual(self.step(1), (True, False))
        self.assertTrue(self.step(1.2)[0])
        self.assertFalse(self.step(1.3)[0])
        self.cam["proj"][0] *= 2
        self.assertEqual(self.step(2), (True, False))
        self.assertEqual(self.step(3, navigating=True), (True, False))
        self.assertEqual(self.step(4, changed=True), (True, False))
        self.assertEqual(self.step(5, frame=2), (True, False))
        self.assertEqual(self.step(6, frame=12), (True, True))
        self.cam["proj"][15] = 0
        self.assertEqual(self.step(7, frame=12), (True, True))

    def test_sampling_never_mutates_scene(self):
        props = SimpleNamespace(interactive=True, samples_per_pixel=4, max_bounces=6)
        self.assertEqual(sampling(props, True), (1, 2))
        self.assertEqual(sampling(props, False), (4, 6))
        props.interactive = False
        self.assertEqual(sampling(props, True), (4, 6))

    def test_display_size(self):
        self.assertEqual(display_size(1280, 720, 1920), (1280, 720))
        self.assertEqual(display_size(3840, 2160, 1920), (1920, 1080))
        self.assertEqual(display_size(2160, 3840, 1280), (720, 1280))
        self.assertEqual(display_size(3840, 2160, 0), (3840, 2160))
        self.assertTrue(all(x % 2 == 0 for x in display_size(815, 1293, 1920)))

    def test_light_edits_skip_geometry_and_unchanged_uploads(self):
        engine = load_engine()
        export = Mock()
        export.export_sun.return_value = dict(sun_elevation=0, sun_azimuth=0, sun_intensity=0)
        export.export_lights.return_value = [1] * 16
        dll = Mock()
        update = SimpleNamespace(id=SimpleNamespace(name='Key', type='LIGHT'))
        with patch.multiple(engine, scene_export=export, dll_wrapper=dll):
            self.assertTrue(engine._sync_lighting(None))
            for _ in range(60):
                self.assertFalse(engine._sync_lighting(None))
            self.assertEqual(export.export_lights.call_count, 1)
            engine._note_object(update)
            self.assertFalse(engine._sync_lighting(None))
            self.assertFalse(engine._ignis_changed_objects)
            self.assertFalse(engine._ignis_deformed_meshes)
            self.assertEqual(dll.upload_lights.call_count, 1)
            export.export_lights.return_value[7] = 10
            engine._note_object(update)
            self.assertTrue(engine._sync_lighting(None))
            self.assertEqual(dll.upload_lights.call_count, 2)


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]])
