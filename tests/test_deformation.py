"""Run with Python and NumPy, or blender -b --factory-startup --python-exit-code 1 -P tests/test_deformation.py."""

import ctypes
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'blender' / 'ignis_rt'))
from deformation import sync_mesh


class Collection:
    def __init__(self, **fields):
        self.fields = fields

    def __len__(self):
        return len(next(iter(self.fields.values())))

    def foreach_get(self, field, out):
        out[:] = self.fields[field].ravel()


class Renderer:
    mapped = True
    fail = False
    uploads = 0

    def map_blas_deform_staging(self, blas, count):
        self.uploads += 1
        if self.mapped:
            self.staging = (ctypes.c_float * (count * 8))()
            return ctypes.addressof(self.staging)

    def commit_blas_deform(self, blas):
        return not self.fail

    def refit_blas(self, blas, pos, count, indices, index_count):
        np.testing.assert_array_equal(indices, np.arange(count))
        self.positions = pos
        return not self.fail

    def upload_mesh_attributes(self, blas, normals, uvs, count, colors):
        self.normals = normals.copy()
        self.uvs = uvs.copy()
        self.colors = colors
        return True

    def upload_mesh_primitive_materials(self, blas, materials, count):
        self.materials = materials
        return True


class TestDeformation(unittest.TestCase):
    def setUp(self):
        self.renderer = Renderer()
        self.positions = np.zeros((40, 3), dtype=np.float32)
        self.mesh = SimpleNamespace(
            vertices=Collection(co=self.positions),
            loop_triangles=Collection(vertices=np.array([[39, 2, 0]]), loops=np.array([[2, 1, 0]])),
            corner_normals=Collection(vector=np.eye(3)),
            uv_layers=SimpleNamespace(active=None), color_attributes=[])
        self.cleared = 0
        self.obj = SimpleNamespace(is_evaluated=False, to_mesh=lambda: self.mesh,
                                   to_mesh_clear=self.clear, material_slots=[])

    def clear(self):
        self.cleared += 1

    def test_update_beyond_prefix_and_skip_identical(self):
        first = sync_mesh(self.obj, 3, self.renderer, {})
        np.testing.assert_array_equal(self.renderer.colors, np.ones((3, 4)))
        np.testing.assert_array_equal(self.renderer.uvs, np.zeros((3, 2)))
        self.assertEqual(sync_mesh(self.obj, 3, self.renderer, {}, first), first)
        self.assertEqual(self.renderer.uploads, 1)
        self.positions[39, 2] = 4.0
        second = sync_mesh(self.obj, 3, self.renderer, {}, first)
        self.assertNotEqual(first, second)
        self.assertEqual(self.renderer.staging[2], 4.0)
        self.assertEqual(self.cleared, 3)

    def test_fallback_and_retriangulation(self):
        self.renderer.mapped = False
        self.positions[39, 0] = 5.0
        first = sync_mesh(self.obj, 1, self.renderer, {})
        self.mesh.loop_triangles.fields['vertices'] = np.array([[2, 0, 39]])
        second = sync_mesh(self.obj, 1, self.renderer, {}, first)
        self.assertNotEqual(first, second)
        self.assertEqual(self.renderer.positions[2, 0], 5.0)
        np.testing.assert_array_equal(self.renderer.normals, np.eye(3)[::-1])

    def test_cleanup_on_failure(self):
        self.renderer.fail = True
        with self.assertRaises(RuntimeError):
            sync_mesh(self.obj, 4, self.renderer, {})
        self.assertEqual(self.cleared, 1)

    def test_corner_attributes_and_material_ids(self):
        self.obj.material_slots = [SimpleNamespace(material=None),
                                   SimpleNamespace(material=SimpleNamespace(name='Lamp', library=None))]
        self.mesh.loop_triangles.fields['material_index'] = np.array([1])
        self.mesh.uv_layers.active = SimpleNamespace(
            data=Collection(uv=np.array([[0, 0], [1, 0], [1, 1]])))
        self.mesh.color_attributes = SimpleNamespace(active_color=SimpleNamespace(
            domain='CORNER', data=Collection(color=np.eye(3, 4))))
        first = sync_mesh(self.obj, 1, self.renderer, {'Lamp': 7})
        self.assertEqual(self.renderer.materials.tolist(), [7])
        np.testing.assert_array_equal(self.renderer.colors, np.eye(3, 4)[::-1])
        np.testing.assert_array_equal(self.renderer.uvs[0], np.ones(2))
        self.mesh.loop_triangles.fields['material_index'][0] = 0
        second = sync_mesh(self.obj, 1, self.renderer, {'Lamp': 7}, first)
        self.assertNotEqual(first, second)
        self.assertEqual(self.renderer.materials.tolist(), [0])

    def test_blender_evaluated_mesh(self):
        try:
            import bpy
        except ImportError:
            self.skipTest("Requires Blender")
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=10, y_subdivisions=10)
        obj = bpy.context.object
        try:
            mesh = obj.data
            attr = mesh.color_attributes.new(name='Tint', type='FLOAT_COLOR', domain='POINT')
            attr.data[39].color = (0.25, 0.5, 0.75, 1.0)
            mesh.update()
            depsgraph = bpy.context.evaluated_depsgraph_get()
            first = sync_mesh(depsgraph.id_eval_get(obj), 0, self.renderer, {})
            self.assertIn(0.75, self.renderer.colors[:, 2])
            mesh.vertices[39].co.z = 2.0
            mesh.update()
            depsgraph.update()
            second = sync_mesh(depsgraph.id_eval_get(obj), 0, self.renderer, {}, first)
            self.assertNotEqual(first, second)
            self.assertIn(2.0, self.renderer.staging)
        finally:
            bpy.data.objects.remove(obj, do_unlink=True)


if __name__ == '__main__':
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestDeformation)
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        raise RuntimeError("Deformation tests failed")
