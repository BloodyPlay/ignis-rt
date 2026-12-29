"""Disposable interactive Blender process only. See tools/run_benchmark.py --walls."""
import csv
import json
import os
from pathlib import Path
import struct
import sys
import time
import traceback
import zlib

import bpy
import gpu
import numpy as np
from bpy_extras.view3d_utils import location_3d_to_region_2d
from mathutils import Vector

out = Path(os.environ["GI_WORK_DIR"]).resolve()
if ("--factory-startup" not in sys.argv or bpy.app.background or bpy.data.filepath or
        out != Path.cwd().resolve() or Path(os.environ['BLENDER_USER_EXTENSIONS']).resolve() != out / 'extensions'):
    raise RuntimeError("Start this test using run_benchmark.py --walls in a fresh process")

from bl_ext.user_default.ignis_rt import engine, dll_wrapper as dll

clock = time.perf_counter
area = next(a for a in bpy.context.screen.areas if a.type == 'VIEW_3D')
region = next(r for r in area.regions if r.type == 'WINDOW')
space = area.spaces.active
space.overlay.show_overlays = False
space.show_gizmo = False
view = space.region_3d
scene = bpy.context.scene
scene.view_settings.view_transform = 'Standard'
scene.view_settings.look = 'None'
scene.view_settings.exposure = 0.0
scene.world.node_tree.nodes.get('Background').inputs['Strength'].default_value = 0.0

bpy.data.objects.remove(bpy.data.objects['Cube'], do_unlink=True)
light = bpy.data.objects['Light']
light.data.type = 'POINT'
light.data.shadow_soft_size = .008
light.data.energy = 45
light.data.color = (1, 1, 1)
X = .06
light.location = (X - .39, .18, .66)


def material(name, albedo):
    m = bpy.data.materials.new(name)
    if not m.node_tree:
        m.use_nodes = True
    p = m.node_tree.nodes.get('Principled BSDF').inputs
    p['Base Color'].default_value = (albedo, albedo, albedo, 1)
    p['Roughness'].default_value = 1
    p['Specular IOR Level'].default_value = 0
    return m


white = material('Diffuse white', .76)
wall = material('Divider', .55)


def slab(location, size):
    bpy.ops.mesh.primitive_cube_add(size=1, location=location)
    obj = bpy.context.object
    obj.dimensions = size
    obj.data.materials.append(white)


# A continuous floor with both near patches on the same triangle and
# inside the same 12 cm cell before the shader applies grid jitter.
slab((X, 0, -.0625), (2, 1.6, .125))
slab((X, 0, 1.5625), (2, 1.6, .125))
for side in (-1, 1):
    slab((X + side * .9375, 0, .75), (.125, 1.6, 1.6))
    slab((X, side * .7375, .75), (2, .125, 1.6))

# A solid prism overlaps the floor and both end walls. Its ridge meets the
# ceiling precisely at the eye, so both sealed interiors are visible in one
# frame without a skylight, camera motion or a cut between measurements.
section = [(-.003, -.04), (.003, -.04), (.003, 1), (0, 1.5), (-.003, 1)]
vertices = [(X + dx, y, z) for y in (-.79, .79) for dx, z in section]
faces = [(0, 1, 2, 3, 4), (9, 8, 7, 6, 5)]
faces += [(i, i + 5, (i + 1) % 5 + 5, (i + 1) % 5) for i in range(5)]
mesh = bpy.data.meshes.new("6 mm opaque wall")
mesh.from_pydata(vertices, [], faces)
mesh.update()
obj = bpy.data.objects.new(mesh.name, mesh)
scene.collection.objects.link(obj)
obj.data.materials.append(wall)

view.view_perspective = 'PERSP'
view.view_rotation = (1, 0, 0, 0)
view.view_location = (X, 0, 0)
view.view_distance = 1.5
space.lens = 75
props = scene.ignis_rt
props.max_bounces = 2
props.samples_per_pixel = 1
props.fps_limit = 0
props.dlss_quality = '3'
props.fps_overlay = 'OFF'
props.surface_gi_size = .12

# Limit the direct-only control to one ray segment at the DLL API boundary.
# The other phases use the add-on exactly as packaged, including DLSS RR.
# Each entry specifies name, Surface GI, indirect-only and illuminated side.
phases = [
    ('direct', False, False, -1),
    ('uncached', False, True, -1),
    ('cached', True, True, -1),
    ('combined', True, False, -1),
    ('reversed', True, False, 1),
]
limit = 45
average_frames = 10
phase = 0
frame = 0
error = None
started = clock()
meta = dict(package=os.environ['GI_SOURCE'], blender=bpy.app.version_string,
            backend=gpu.platform.backend_type_get(), gpu=gpu.platform.renderer_get(),
            cell_m=round(props.surface_gi_size, 4), wall_mm=6, near_mm=34, far_mm=300,
            sample_width_mm=16, sample_height_mm=90, average_frames=average_frames)
samples = {name: [] for name, *_ in phases}
captures = {}
original = dll.set_int
texture = engine._draw_texture_flipped
gl = dll.draw_gl


def set_int(key, value):
    return original(key, 1 if key == 'max_bounces' and phase == 0 else value)


def prepare():
    _, props.surface_gi, props.indirect_only, side = phases[phase]
    light.location.x = X + side * .39
    area.tag_redraw()


def pixel(x, y):
    p = location_3d_to_region_2d(region, view, Vector((X + x, y, 0)))
    return round(p.x), round(p.y)


def collect(w, h):
    global frame, error
    if error:
        return
    try:
        frame += 1
        if not limit - average_frames < frame <= limit:
            return
        name, _, _, side = phases[phase]
        target = gpu.state.active_framebuffer_get()
        if 'viewport' not in meta:
            meta.update(viewport=[w, h], dlss_rr=dll.get_int('dlss_rr_active'))
        if frame == limit:
            raw = target.read_color(0, 0, w, h, 4, 0, 'FLOAT')
            rgb = np.asarray(raw).reshape(h, w, 4)[::-1, :, :3]
            captures[name] = np.rint(np.clip(rgb, 0, 1) * 255).astype(np.uint8)
        row = []
        # Measure mean display RGB in equal-sized patches, relative to the
        # lamp side so the final phase also checks the opposite direction.
        for dx in (side * .034, -side * .034, -side * .30):
            x0, y0 = pixel(dx - .008, .135)
            x1, y1 = pixel(dx + .008, .225)
            if not (0 < x0 < x1 < w and 0 < y0 < y1 < h):
                raise RuntimeError("Probe outside camera field")
            raw = target.read_color(x0, y0, x1 - x0, y1 - y0, 4, 0, 'FLOAT')
            rgb = np.asarray(raw).reshape(-1, 4)[:, :3]
            row.append(rgb.mean(dtype=np.float64))
        samples[name].append(row)
    except Exception:
        error = traceback.format_exc()


def draw_texture(tex, w, h):
    texture(tex, w, h)
    collect(w, h)


def draw_gl(w, h):
    ok = gl(w, h)
    if ok:
        collect(w, h)
    return ok


def save_png(name, rgb):
    def chunk(tag, data):
        return struct.pack('>I', len(data)) + tag + data + struct.pack('>I', zlib.crc32(tag+data))
    h, w, _ = rgb.shape
    header = struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0)
    data = b''.join(b'\0'+line.tobytes() for line in rgb)
    (out / (name+'.png')).write_bytes(b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR', header)
                                      + chunk(b'IDAT', zlib.compress(data, 2)) + chunk(b'IEND', b''))


def summarize():
    for name, rgb in captures.items():
        save_png(name, rgb)
    with (out / 'probe.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['phase', 'frame', 'lit', 'dark_near', 'dark_far'])
        for name, rows in samples.items():
            for n, row in enumerate(rows, start=limit - average_frames + 1):
                writer.writerow([name, n, *row])

    for name, surface, indirect, _ in phases:
        data = np.array(samples[name])
        if data.shape != (average_frames, 3) or not np.isfinite(data).all():
            raise RuntimeError(f"Invalid framebuffer samples for {name}")
        lit, near, far = data.mean(axis=0)
        result = meta[name]
        # An all-black viewport or disabled Surface GI must never pass.
        matching = (result['segments'] == (1 if name == 'direct' else 2) and
                    result['surface'] == surface and result['active'] == surface and
                    result['indirect'] == indirect)
        isolated = bool(lit > .10 and near < .01 and far < .01 and matching)
        result.update(lit=round(lit, 6), dark_near=round(near, 6), dark_far=round(far, 6),
                      ratio_pct=round(100 * near / max(lit, 1e-8), 3), isolated=isolated)
    meta['controls_ok'] = meta['direct']['isolated'] and meta['uncached']['isolated']
    meta['pass'] = all(meta[name]['isolated'] for name, *_ in phases)
    (out / 'summary.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')


def finish():
    try:
        if error:
            print(error, flush=True)
        else:
            summarize()
    finally:
        bpy.ops.wm.quit_blender()


def tick():
    global phase, frame, error
    if clock() - started > 240:
        error = "Wall probe timeout"
    if frame >= limit and not error:
        meta[phases[phase][0]] = dict(segments=dll.get_int('max_bounces'),
                                      surface=dll.get_int('surface_gi'),
                                      active=dll.get_int('surface_gi_active'),
                                      indirect=dll.get_int('indirect_only'))
        if phase + 1 < len(phases):
            phase += 1
            frame = 0
            prepare()
            return .002
    if error or frame >= limit:
        dll.set_int, engine._draw_texture_flipped, dll.draw_gl = original, texture, gl
        space.shading.type = 'SOLID'
        bpy.app.timers.register(finish, first_interval=.18)
        return None
    return .002


def begin():
    dll.set_int, engine._draw_texture_flipped, dll.draw_gl = set_int, draw_texture, draw_gl
    prepare()
    with bpy.context.temp_override(area=area, region=region):
        if bpy.ops.ignis.realtime() != {'FINISHED'}:
            raise RuntimeError("Could not start the Ignis RT viewport")
    bpy.app.timers.register(tick, first_interval=.01)


bpy.app.timers.register(begin, first_interval=.4)
