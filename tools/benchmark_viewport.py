"""Time a real Blender viewport in a disposable --factory-startup process."""

import math
import sys
import time

import bpy
import gpu
import numpy as np
from mathutils import Quaternion


if "--factory-startup" not in sys.argv or bpy.data.filepath or bpy.app.background:
    raise RuntimeError("Run as a separate interactive --factory-startup process")

from bl_ext.user_default.ignis_rt import dll_wrapper as dll


area = next(a for a in bpy.context.screen.areas if a.type == 'VIEW_3D')
space = area.spaces.active
space.overlay.show_overlays = False
region = next(r for r in area.regions if r.type == 'WINDOW')
view = space.region_3d
rotation = view.view_rotation.copy()
cube = bpy.data.objects['Cube']
light = bpy.data.objects['Light']
bpy.ops.mesh.primitive_plane_add(size=24, location=(0, 0, -1.05))
for i in range(-2, 3):
    for j in range(-2, 3):
        if i == j == 0:
            continue
        bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=32, radius=0.8,
                                             location=(i * 2.35, j * 2.35, -0.2))
        mat = bpy.data.materials.new(f"Sphere {i}, {j}")
        if not mat.node_tree:
            mat.use_nodes = True
        node = mat.node_tree.nodes.get('Principled BSDF')
        node.inputs['Base Color'].default_value = (0.09 + 0.18 * (i + 2), 0.2, 0.08 + 0.16 * (j + 2), 1)
        node.inputs['Metallic'].default_value = 0.65
        node.inputs['Roughness'].default_value = 0.2
        bpy.context.object.data.materials.append(mat)

times = []
original = dll.render_frame
started = time.perf_counter()


def render_frame():
    original()
    if not times:
        print("Viewport", region.width, region.height, gpu.platform.backend_type_get(),
              "DLSS RR", dll.get_int("dlss_rr_active"))
    times.append(time.perf_counter())


def finish():
    bpy.ops.wm.quit_blender()


def tick():
    n = len(times)
    if n > 285 or time.perf_counter() - started > 180:
        dll.render_frame = original
        space.shading.type = 'SOLID'
        if n <= 285:
            print("Timed out after", n, "frames")
        for label, first, last in (("Orbit", 30, 125), ("Move", 137, 190),
                                   ("Light", 209, 245), ("Still", 272, 285)):
            if n > last:
                dt = np.diff(times[first:last + 1])
                print(f"{label} {1 / dt.mean():.1f} FPS, p95 {np.percentile(dt, 95) * 1000:.1f} ms")
        bpy.app.timers.register(finish, first_interval=0.25)
        return None
    if 5 <= n < 130:
        view.view_rotation = Quaternion((0, 0, 1), n * 0.012) @ rotation
        area.tag_redraw()
    elif 130 <= n < 200:
        cube.location.z = math.sin(n * 0.1) + 1
    elif 200 <= n < 250:
        light.data.energy = 900 + 400 * math.sin(n * 0.1)
    return 0.003


def start():
    dll.render_frame = render_frame
    with bpy.context.temp_override(area=area, region=region):
        bpy.ops.ignis.realtime()
    bpy.app.timers.register(tick, first_interval=0.01)


bpy.app.timers.register(start, first_interval=0.4)
