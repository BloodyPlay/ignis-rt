"""Material/texture sync regressions. Requires Python and NumPy, no Blender or DLL."""

import importlib
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

# Keep NumPy's native modules loaded when patch.dict restores sys.modules.
# Individual viewport tests can load a second isolated copy of the engine.
import numpy  # noqa: F401


def load_engine():
    # Bypass add-on registration, but exercise the actual export and live-update code.
    addon = ModuleType("_texture_test")
    addon.__path__ = [str(Path(__file__).resolve().parents[1] / "blender" / "ignis_rt")]
    bpy = NS(types=NS(RenderEngine=object),
             app=NS(handlers=NS(persistent=lambda fn: fn)))
    modules = {
        addon.__name__: addon,
        "_texture_test.loading_screen": Mock(),
        "bpy": bpy, "blf": Mock(), "gpu": Mock(), "gpu_extras.batch": Mock(),
    }
    with patch.dict(sys.modules, modules):
        return importlib.import_module("_texture_test.engine")


engine = load_engine()
export = engine.scene_export


def image(pointer=1):
    return NS(name="Shared name", as_pointer=lambda: pointer, size=[4, 4], packed_file=None,
              colorspace_settings=NS(name="sRGB", is_data=False))


def texture(im):
    return dict(binding_key=export.texture_binding_key(im, "scene_linear_f16"),
                image_ref=im, name=im.name, data=None)


class TextureBindings(unittest.TestCase):
    def test_evaluated_image_identity_and_color_settings(self):
        a = image()
        evaluated = image(2)
        evaluated.original = a
        self.assertEqual(texture(a)["binding_key"], texture(evaluated)["binding_key"])
        self.assertNotEqual(texture(a)["binding_key"], texture(image(3))["binding_key"])
        evaluated.colorspace_settings.name = "Linear"
        self.assertNotEqual(texture(a)["binding_key"], texture(evaluated)["binding_key"])

    def test_material_export_deduplicates_by_image_and_baked_ramp(self):
        a, b = image(), image(2)
        node = NS(type="BSDF_PRINCIPLED", inputs={})
        mat = NS(name="Paint", library=None, use_nodes=True, node_tree=NS(nodes=[node]))
        bare = NS(name="Bare", library=None, use_nodes=False)
        obj = NS(type="MESH", name="Mesh", hide_viewport=False,
                 material_slots=[NS(material=mat), NS(material=bare)])
        graph = NS(object_instances=[NS(object=obj, show_self=True)])
        slots = []

        def compile_shader(shader, register_image, **kwargs):
            for im, pos in [(a, 0), (a, 0), (b, 0), (a, 0.5)]:
                ramp = NS(elements=[NS(position=pos, color=[0, 0, 1, 1])])
                slots.append(register_image(im, NS(color_ramp=ramp)))

        with patch.dict(sys.modules, bpy=engine.bpy), patch.object(export, "_compile_node_vm", compile_shader):
            _, mapping, textures = export.export_materials(graph)
        self.assertEqual(mapping, {"Paint": 0, "Bare": 1})
        self.assertEqual(slots, [0, 0, 1, 2])
        before = export.texture_bindings(textures)
        with patch.object(export, "_bake_ramp_into_pixels", return_value=b"pixels"):
            for tex in textures:
                self.assertTrue(export.extract_texture_bytes(tex))
        self.assertEqual(before, export.texture_bindings(textures))
        self.assertEqual(len(set(before)), 3)

        slots.clear()
        with patch.dict(sys.modules, bpy=engine.bpy), patch.object(export, "_compile_node_vm", compile_shader), \
                patch.object(export, "MAX_TEXTURE_DESCRIPTORS", 1):
            _, _, limited = export.export_materials(graph, existing_mapping=mapping)
        self.assertEqual(slots, [0, 0, export._NO_TEX, export._NO_TEX])
        self.assertEqual(len(limited), 1)

    def test_live_updates_never_append_to_existing_texture_table(self):
        a, b = image(), image(2)
        mapping = {"Paint": 0}
        bindings = export.texture_bindings([texture(a), texture(b)])
        instance = engine.IgnisRenderEngine()
        dll = Mock()
        with patch.multiple(engine, _ignis_texture_bindings=bindings, dll_wrapper=dll,
                            _ignis_mat_name_to_index=mapping, _ignis_tex_manager=123), \
                patch.object(export, "export_materials") as pack, \
                patch.object(export, "extract_texture_bytes") as extract:
            for value in range(40):
                pack.return_value = (bytes([value]), mapping, [texture(a), texture(b)])
                self.assertTrue(instance._update_materials(None))
            for changed in ([texture(b), texture(a)], [texture(a)], []):
                pack.return_value = (b"new", mapping, changed)
                self.assertFalse(instance._update_materials(None))
            pack.return_value = (b"new", {"Other": 0}, [texture(a), texture(b)])
            self.assertFalse(instance._update_materials(None))
            extract.assert_not_called()
        self.assertEqual(dll.upload_materials.call_count, 40)
        dll.texture_manager_add.assert_not_called()
        dll.texture_manager_upload_all.assert_not_called()
        dll.update_texture_descriptors.assert_not_called()

    def test_failed_texture_keeps_its_slot(self):
        dll = Mock()
        dll.texture_manager_add.return_value = 0
        instance = engine.IgnisRenderEngine()
        with patch.multiple(engine, _load_stage=engine.LOAD_MATERIALS, _load_tex_idx=0,
                            _load_materials_data=b"mat", _load_textures_list=[texture(image())],
                            dll_wrapper=dll, _ignis_tex_manager=123, _log=Mock()), \
                patch.object(export, "extract_texture_bytes", return_value=False):
            instance._tick_staged_load(None)
            self.assertEqual(engine._load_stage, engine.LOAD_TEX_UPLOAD)
        self.assertEqual(dll.texture_manager_add.call_args.args[3:], (4, 1, 1, 1, 28))


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]])
