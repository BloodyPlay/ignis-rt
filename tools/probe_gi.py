"""Disposable interactive Blender process only. See tools/run_benchmark.py --gi."""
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
    raise RuntimeError("Start this test using run_benchmark.py --gi in a fresh process")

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
light.data.shadow_soft_size = 0.01
light.data.color = (1, 1, 1)
power = 320.0
light.data.energy = power
light.location = (-1.45, 0, 2.95)


def slab(name, center, size, color):
    bpy.ops.mesh.primitive_cube_add(size=1, location=center)
    obj = bpy.context.object
    obj.name = name
    obj.dimensions = size
    mat = bpy.data.materials.new(name)
    if not mat.node_tree:
        mat.use_nodes = True
    node = mat.node_tree.nodes.get('Principled BSDF')
    node.inputs['Base Color'].default_value = (*color, 1)
    node.inputs['Specular IOR Level'].default_value = 0
    node.inputs['Roughness'].default_value = 1
    obj.data.materials.append(mat)


# A white point source moves to opposite sides of a dark room. Direct paths
# to the floor probe cross the canopy at x=+/-0.76, within its +/-1.04 edge.
slab('Floor', (0, 0, -0.05), (4.4, 4.6, .1), (.72, .72, .72))
slab('Red wall', (-2.25, 0, 1.65), (.1, 4.6, 3.3), (.84, .035, .012))
slab('Blue wall', (2.25, 0, 1.65), (.1, 4.6, 3.3), (.015, .07, .86))
slab('Rear', (0, 2.35, 1.65), (4.4, .1, 3.3), (.26, .26, .26))
slab('Ceiling', (0, 0, 3.35), (4.4, 4.6, .1), (.20, .20, .20))
slab('Baffle', (0, 0, 1.55), (2.08, 1.5, .07), (.015, .015, .015))

target = Vector((0, 0, 1.3))
forward = target - Vector((0, -6.5, 2.55))
view.view_perspective = 'PERSP'
view.view_rotation = forward.to_track_quat('-Z', 'Y')
view.view_location = target
view.view_distance = forward.length
space.lens = 53
props = scene.ignis_rt
props.max_bounces = 2
props.samples_per_pixel = 1
props.fps_limit = 0
props.dlss_quality = '3'
props.fps_overlay = 'OFF'
options = json.loads(os.environ["GI_OPTIONS"])
for key, value in options.items():
    setattr(props, key, value)

# The first phase is the ONLY one using a test-only bounce limit. The regular
# add-on is unmodified for all GI and lighting-change measurements.
phases = [('direct', 40), ('left', 42), ('pace', 58), ('right', 45), ('return', 45), ('dark', 33)]
phase = 0
frame = 0
phase_start = clock()
started = clock()
error = None
meta = dict(package=os.environ["GI_SOURCE"], blender=bpy.app.version_string,
            backend=gpu.platform.backend_type_get(), gpu=gpu.platform.renderer_get(),
            spp=props.samples_per_pixel, bounces=props.max_bounces,
            dlss_quality=props.dlss_quality, options=options)
rows = []
fps_times = []
captures = {}
light_events = []
old_set, old_lights = dll.set_int, dll.upload_lights
old_tex, old_gl = engine._draw_texture_flipped, dll.draw_gl


def set_value(key, value):
    if key == 'max_bounces' and phase == 0:
        value = 1
    return old_set(key, value)


def update_lights(data, count):
    light_events.append((phases[phase][0], frame + 1, count, float(data[0]) if count else None,
                         float(data[7]) if count else None))
    return old_lights(data, count)


def observe(w, h):
    global frame, error
    if error:
        return
    try:
        stamp = clock()
        frame += 1
        name, duration = phases[phase]
        if name == 'pace':
            fps_times.append(stamp)
            return
        if not rows:
            meta.update(viewport=[w, h], display=[dll.get_int("render_width"), dll.get_int("render_height")],
                        dlss_rr=dll.get_int("dlss_rr_active"),
                        surface_gi_direct=dll.get_int("surface_gi_active"))
            center = location_3d_to_region_2d(region, view, Vector((0, 0, 0)))
            if center is None:
                raise RuntimeError("Probe outside camera field")
            meta["probe"] = [round(center.x), round(center.y)]
            meta["patch_size"] = [34, 12]
        if name == 'left' and frame == 1:
            meta["surface_gi"] = dll.get_int("surface_gi_active")
        x, y = meta["probe"]
        pw, ph = meta["patch_size"]
        fb = gpu.state.active_framebuffer_get()
        patch = fb.read_color(x - pw//2, y - ph//2, pw, ph, 4, 0, 'FLOAT')
        rgb = np.asarray(patch).reshape(-1, 4)[:, :3].mean(axis=0, dtype=np.float64)
        rows.append((name, frame, (clock()-phase_start)*1000, *rgb, dll.get_int('max_bounces')))
        if frame == duration - 2:
            raw = fb.read_color(0, 0, w, h, 4, 0, 'FLOAT')
            rgb = np.asarray(raw).reshape(h, w, 4)[::-1, :, :3]
            captures[name] = np.rint(255*np.clip(rgb, 0, 1)).astype(np.uint8)
    except Exception:
        error = traceback.format_exc()
        print(error, flush=True)


def texture_draw(tex, w, h):
    old_tex(tex, w, h)
    observe(w, h)


def draw_gl(w, h):
    ok = old_gl(w, h)
    if ok:
        observe(w, h)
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
        writer.writerow(['phase','frame','elapsed_ms','r','g','b','native_bounces'])
        writer.writerows(rows)
    dt = np.diff(fps_times[3:])
    meta.update(fps=round(1/dt.mean(),2), p95_ms=round(np.percentile(dt,95)*1000,2),
                timed_frames=len(dt), light_uploads=light_events)
    samples = {}
    for name in captures:
        samples[name] = np.array([row[2:6] for row in rows if row[0] == name])
    settled = {name: s[-10:,1:].mean(axis=0) for name, s in samples.items()}
    meta['settled_rgb'] = {name: rgb.round(5).tolist() for name, rgb in settled.items()}
    meta['response'] = {}
    for old, new in [('left','right'), ('right','return'), ('return','dark')]:
        change = settled[new]-settled[old]
        responses = (samples[new][:,1:] - settled[old]) @ change / max(change@change,1e-10)
        values = {}
        for percent in (50,90):
            crossing = next((i for i in range(len(responses)-1)
                             if min(responses[i:i+2]) >= percent/100), None)
            values[str(percent)] = (dict(frame=crossing+1, ms=round(samples[new][crossing,0],2))
                                    if crossing is not None else None)
        meta['response'][new] = values
    meta['indirect_verified'] = bool(
        meta['surface_gi_direct'] == 0 and
        settled['direct'].max() < .05 and settled['dark'].max() < .05 and
        settled['left'][0] - settled['left'][2] > .04 and
        settled['right'][2] - settled['right'][0] > .04 and
        settled['return'][0] - settled['return'][2] > .04 and
        all(row[6] == 1 for row in rows if row[0] == 'direct'))
    (out / 'summary.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')


def finish():
    try:
        if not error:
            summarize()
    finally:
        bpy.ops.wm.quit_blender()


def tick():
    global phase, frame, phase_start, error
    if clock()-started > 240:
        error = 'GI timeout'
    if error or (frame >= phases[phase][1] and phase+1 == len(phases)):
        dll.set_int, dll.upload_lights = old_set, old_lights
        engine._draw_texture_flipped, dll.draw_gl = old_tex, old_gl
        space.shading.type = 'SOLID'
        if error:
            print(error, flush=True)
        bpy.app.timers.register(finish, first_interval=.15)
        return None
    if frame >= phases[phase][1]:
        phase += 1
        phase_start = clock()
        frame = 0
        name = phases[phase][0]
        if name == 'left':
            old_set("reset_history", 1)
        elif name == 'right':
            light.location.x = 1.45
        elif name == 'return':
            light.location.x = -1.45
        elif name == 'dark':
            light.data.energy = 0
        area.tag_redraw()
    return .002


def begin():
    dll.set_int, dll.upload_lights = set_value, update_lights
    engine._draw_texture_flipped, dll.draw_gl = texture_draw, draw_gl
    with bpy.context.temp_override(area=area, region=region):
        assert bpy.ops.ignis.realtime() == {'FINISHED'}
    bpy.app.timers.register(tick, first_interval=.01)


bpy.app.timers.register(begin, first_interval=.4)
