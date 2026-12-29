"""Batch updates of evaluated Blender meshes using the Ignis 0.2.1 ABI."""

import ctypes
import hashlib

import numpy as np


def _read(collection, field, width, dtype=np.float32):
    data = np.empty(len(collection) * width, dtype=dtype)
    collection.foreach_get(field, data)
    return data.reshape(-1, width) if width > 1 else data


def _signature(*arrays):
    # Hash contiguous input buffers directly. A prefix of the mesh misses local
    # edits, and positions alone miss retriangulation, normal and UV changes.
    h = hashlib.sha256()
    for array in arrays:
        if array is not None:
            h.update(array.nbytes.to_bytes(8, "little"))
            h.update(array)
    return h.digest()


def _material_ids(obj, triangles, material_map):
    default = material_map.get('__ignis_default__', 0)
    slots = []
    for slot in obj.material_slots:
        mat = slot.material
        if mat is None:
            slots.append(default)
            continue
        key = f"{mat.library.filepath}:{mat.name}" if mat.library else mat.name
        slots.append(material_map.get(key, default))
    if len(slots) <= 1:
        return np.full(len(triangles), slots[0] if slots else default, dtype=np.uint32)
    indices = _read(triangles, 'material_index', 1, np.int32)
    return np.take(np.asarray(slots, dtype=np.uint32), indices, mode='clip')


def _colors(mesh, vertices, loops):
    attrs = mesh.color_attributes
    if not attrs:
        return None
    layer = attrs.active_color or attrs[0]
    if layer.domain not in ('CORNER', 'POINT'):
        return None
    colors = _read(layer.data, 'color', 4)
    return colors[loops if layer.domain == 'CORNER' else vertices]


def sync_mesh(obj, blas, renderer, material_map, previous=None):
    """Return a cache key only after a successful update, or reuse the old key."""
    # Borrow the evaluated object-mode mesh when possible. Edit mode may need
    # Blender to materialize a temporary mesh from its editing representation.
    if obj.is_evaluated and obj.type == 'MESH' and obj.mode == 'OBJECT':
        return _sync(obj, obj.data, blas, renderer, material_map, previous)
    mesh = obj.to_mesh()
    try:
        return _sync(obj, mesh, blas, renderer, material_map, previous)
    finally:
        obj.to_mesh_clear()


def _sync(obj, mesh, blas, renderer, material_map, previous):
    if mesh is None:
        raise ValueError("No evaluated mesh")
    triangles = mesh.loop_triangles
    if not len(triangles):
        mesh.calc_loop_triangles()
        triangles = mesh.loop_triangles
    count = len(triangles) * 3
    if not count:
        raise ValueError("Empty mesh requires scene resync")

    vertices = _read(triangles, 'vertices', 3, np.int32).ravel()
    loops = _read(triangles, 'loops', 3, np.int32).ravel()
    positions = _read(mesh.vertices, 'co', 3)
    normals = _read(mesh.corner_normals, 'vector', 3)
    uv_layer = mesh.uv_layers.active
    uvs = _read(uv_layer.data, 'uv', 2) if uv_layer else None
    colors = _colors(mesh, vertices, loops)
    materials = _material_ids(obj, triangles, material_map)
    signature = (_signature(positions, vertices, loops, normals, uvs),
                 (count, _signature(colors)), _signature(materials))
    if signature == previous:
        return previous

    # The initial export may deduplicate vertices. The native deformation
    # path expands to identity indices but keeps the old color and material
    # buffers. Refresh them on the first update and whenever they change.
    colors_changed = previous is None or signature[1] != previous[1]
    ptr = renderer.map_blas_deform_staging(blas, count)
    if ptr:
        staging = np.ctypeslib.as_array((ctypes.c_float * (count * 8)).from_address(ptr))
    else:
        staging = np.empty(count * 8, dtype=np.float32)
    pos = staging[:count * 3].reshape(-1, 3)
    norm = staging[count * 3:count * 6].reshape(-1, 3)
    uv = staging[count * 6:].reshape(-1, 2)
    np.take(positions, vertices, axis=0, out=pos, mode='clip')
    np.take(normals, loops, axis=0, out=norm, mode='clip')
    if uvs is None:
        uv.fill(0)
    else:
        np.take(uvs, loops, axis=0, out=uv, mode='clip')

    if ptr:
        ok = renderer.commit_blas_deform(blas)
    else:
        ok = renderer.refit_blas(blas, pos, count, np.arange(count, dtype=np.uint32), count)
    if not ok:
        raise RuntimeError("BLAS update failed")
    if colors_changed or not ptr:
        if colors_changed and colors is None:
            colors = np.ones((count, 4), dtype=np.float32)
        if not renderer.upload_mesh_attributes(blas, norm, uv, count, colors):
            raise RuntimeError("Mesh attribute update failed")
    if previous is None or signature[2] != previous[2]:
        if not renderer.upload_mesh_primitive_materials(blas, materials, len(triangles)):
            raise RuntimeError("Mesh material update failed")
    return signature
