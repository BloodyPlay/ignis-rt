"""Regression tests for the real-time viewport without Blender or a GPU."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'blender' / 'ignis_rt'))
from realtime import Motion, display_size, display_settings, sampling, light_jump, TARGET_EDGE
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

    def test_frame_budget_is_reversible(self):
        props = SimpleNamespace(interactive=True, samples_per_pixel=4, max_bounces=6,
                                dlss_quality="4", display_limit="1920", target_60=True)
        self.assertEqual(display_settings(props), (2, TARGET_EDGE))
        self.assertEqual(sampling(props, True), (1, 2))
        self.assertEqual(sampling(props, False), (1, 2))
        props.target_60 = False
        self.assertEqual(display_settings(props), (4, 1920))
        self.assertEqual(sampling(props, False), (4, 6))

    def test_history_resets_on_motion_and_appearance_changes(self):
        track = self.motion.accumulate
        self.assertEqual(track(True, False, "AgX"), 0)
        self.assertEqual(track(True, False, "AgX"), 1)
        for i in range(500):
            self.assertEqual(track(True, False, "AgX"), min(i + 2, 250))
        self.assertEqual(track(True, True, "AgX"), 0)
        self.assertEqual(track(True, False, "AgX"), 1)
        self.assertEqual(track(True, False, "Standard"), 0)
        self.assertEqual(track(True, False, "Standard"), 1)
        self.assertEqual(track(False, False, "Standard"), 0)

    def test_motion_uses_only_two_frame_reprojection(self):
        track = self.motion.accumulate
        self.assertEqual(track(True, True, "AgX", True), 0)
        self.assertEqual(track(True, False, "AgX", True), 1)
        self.assertEqual(track(True, False, "AgX", True), 2)
        self.assertEqual(track(True, False, "AgX", True), 2)
        self.assertEqual(track(True, False, "AgX", False), 3)
        self.assertEqual(track(True, False, "AgX", True), 2)
        self.assertEqual(track(True, True, "AgX", True), 0)

    @staticmethod
    def lamp(x, energy=1):
        return (x, 0, 3, 10, 1, 0.9, 0.8, energy, 0, 0, -1, 0.1, 1, 0, 0, 0.1)

    def test_many_lamps_and_cuts(self):
        first = self.lamp(1, 10)
        old = first + self.lamp(2)
        self.assertFalse(light_jump(old, first + self.lamp(2.1), .12))
        self.assertTrue(light_jump(old, first + self.lamp(-1), .12))
        self.assertTrue(light_jump(old, first + self.lamp(2, 0), .12))
        self.assertTrue(light_jump(old, first, .12))

    def test_relight_during_animation(self):
        props = SimpleNamespace(surface_gi=True, surface_gi_size=.12,
                                surface_gi_history=8, indirect_only=False, debug_view='0',
                                backface_culling=False, hybrid_rasterization=True)
        def step(t, x, changed=True, edit=False):
            return self.motion.relight(t, props, (1, 1, 1), changed, edit, self.lamp(x), {})
        self.assertEqual(step(0, 0), (True, True, 2))
        self.assertEqual(step(.03, .1), (False, False, 2))
        self.assertEqual(step(.06, 3), (True, True, 2))
        self.assertEqual(step(.09, 3.1), (False, False, 2))
        self.assertEqual(step(.3, 3.1, False), (False, False, 8))
        self.assertEqual(step(.4, 3.1, False, True), (True, False, 8))
        props.indirect_only = True
        self.assertEqual(step(.5, 3.1, False), (True, True, 8))
        props.surface_gi_size = .08
        self.assertEqual(step(.6, 3.1, False), (True, True, 8))
        props.surface_gi_history = 1
        self.assertEqual(step(.7, 3.2), (True, True, 1))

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
