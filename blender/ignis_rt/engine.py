"""Ignis RT render engine for Blender viewport."""

import ctypes
import math
import os
import time
import traceback

import blf
import bpy
import gpu
import numpy as np
from gpu_extras.batch import batch_for_shader

from . import dll_wrapper
from . import scene_export, realtime
from .dll_wrapper import TLASInstance


# ── Python-side logger (writes to same .log as the C++ DLL) ──
_log_file = None
_log_path = ""


def _log_init():
    """Open the log file for Python-side writing (append mode, shared with C++)."""
    global _log_file, _log_path
    if _log_file is not None:
        return
    try:
        from . import get_log_path
        _log_path = get_log_path()
        _log_file = open(_log_path, "a", encoding="utf-8")
    except Exception:
        _log_path = ""
        _log_file = None


def _log(msg):
    """Write to both console and log file (flush immediately for crash safety)."""
    line = f"[ignis-py] {msg}"
    print(line)
    global _log_file
    if _log_file is None:
        _log_init()
    if _log_file is not None:
        try:
            _log_file.write(line + "\n")
            _log_file.flush()
            # Removed os.fsync() — caused periodic micro-stutters during rendering.
            # flush() alone ensures data reaches the OS write buffer.
        except Exception:
            pass


def _log_exception(context_msg):
    """Log a full exception traceback to the log file."""
    tb = traceback.format_exc()
    _log(f"EXCEPTION in {context_msg}:\n{tb}")


def _log_close():
    """Flush and close the log file."""
    global _log_file
    if _log_file is not None:
        try:
            _log_file.flush()
            _log_file.close()
        except Exception:
            pass
        _log_file = None


_BRADFORD_M = np.array(
    (
        (0.8951, 0.2664, -0.1614),
        (-0.7502, 1.7135, 0.0367),
        (0.0389, -0.0685, 1.0296),
    ),
    dtype=np.float64,
)
_BRADFORD_M_INV = np.linalg.inv(_BRADFORD_M)
def _curve_mapping_signature(curve_mapping):
    """Hash Blender's RGB curves from evaluated samples instead of control points."""
    curve_mapping.initialize()
    probe_x = (-4.0, -2.0, -1.0, -0.5, 0.0, 0.125, 0.25, 0.5, 0.75, 1.0, 2.0, 4.0)
    black = tuple(round(float(v), 7) for v in curve_mapping.black_level[:3])
    white = tuple(round(float(v), 7) for v in curve_mapping.white_level[:3])
    rgb_curves = curve_mapping.curves[:3]
    curves = []
    for curve in rgb_curves:
        samples = []
        for x in probe_x:
            samples.append(round(float(curve_mapping.evaluate(curve, x)), 7))
        curves.append(tuple(samples))
    return (black, white, tuple(curves))


def _apply_curve_mapping_rgb(curve_mapping, color):
    """Match Blender's pre-display RGB curve evaluation.

    Blender reference:
    - source/blender/imbuf/opencolorio/shaders/gpu_shader_display_transform_frag.glsl
      `curvemapping_evaluate_premulRGBF()`
    """
    curve_mapping.initialize()
    black = np.array(curve_mapping.black_level[:3], dtype=np.float64)
    white = np.array(curve_mapping.white_level[:3], dtype=np.float64)
    bwmul = 1.0 / np.maximum(white - black, 1e-20)
    premul = (np.asarray(color, dtype=np.float64) - black) * bwmul
    rgb_curves = curve_mapping.curves[:3]
    return np.array(
        [float(curve_mapping.evaluate(rgb_curves[i], float(premul[i]))) for i in range(3)],
        dtype=np.float64,
    )


def _ocio_matrix3x3(config, src_name, dst_name):
    """Extract a linear 3x3 matrix from OCIO by transforming the RGB basis."""
    cpu = config.getProcessor(src_name, dst_name).getDefaultCPUProcessor()
    cols = []
    for axis in ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]):
        cols.append(np.array(cpu.applyRGB(axis), dtype=np.float64))
    return np.column_stack(cols)


def _chromatic_adaptation_matrix(source_xyz, target_xyz):
    """Bradford chromatic adaptation.

    Blender reference:
    - source/blender/blenlib/intern/math_color.cc `chromatic_adaption_matrix()`
    """
    src_lms = _BRADFORD_M @ np.asarray(source_xyz, dtype=np.float64)
    dst_lms = _BRADFORD_M @ np.asarray(target_xyz, dtype=np.float64)
    scale = np.diag(dst_lms / np.maximum(src_lms, 1e-20))
    return _BRADFORD_M_INV @ scale @ _BRADFORD_M


def _build_scene_linear_matrix(config, view_settings):
    """Match Blender's scene-linear exposure + white-balance stage.

    Blender references:
    - source/blender/imbuf/intern/colormanagement.cc
      `display_parameters.scale = powf(2.0f, exposure)`
    - source/blender/imbuf/opencolorio/intern/libocio/libocio_display_processor.cc
      `create_ocio_display_processor()` applies exposure/white balance before display transform
    - source/blender/imbuf/opencolorio/intern/white_point.cc
      `calculate_white_point_matrix()`
    """
    scale = 2.0 ** float(view_settings.exposure)
    matrix = np.identity(3, dtype=np.float64) * scale

    if getattr(view_settings, "use_white_balance", False):
        scene_to_xyz = _ocio_matrix3x3(config, "scene_linear", "XYZ")
        xyz_to_scene = _ocio_matrix3x3(config, "XYZ", "scene_linear")
        source_scene_wp = np.array(view_settings.white_balance_whitepoint[:3], dtype=np.float64)
        source_xyz = scene_to_xyz @ source_scene_wp
        target_xyz = scene_to_xyz @ np.array((1.0, 1.0, 1.0), dtype=np.float64)
        matrix = matrix @ (xyz_to_scene @ _chromatic_adaptation_matrix(source_xyz, target_xyz) @ scene_to_xyz)

    return matrix


def _build_display_processor(config, display_name, view_settings, from_colorspace=None):
    """Create the OCIO display processor for Ignis' viewport path.

    Blender reference:
    - source/blender/imbuf/opencolorio/intern/libocio/libocio_display_processor.cc
      `create_ocio_display_transform()` and `create_ocio_display_processor()`
    """
    import PyOpenColorIO as ocio

    group = ocio.GroupTransform()
    source_colorspace = from_colorspace or ocio.ROLE_SCENE_LINEAR
    use_look = False
    look_name = getattr(view_settings, "look", "")
    if look_name and look_name != "None":
        try:
            look_output = None
            if hasattr(ocio.LookTransform, "GetLooksResultColorSpace"):
                look_output = ocio.LookTransform.GetLooksResultColorSpace(
                    config, config.getCurrentContext(), look_name
                )

            view_colorspace_name = config.getDisplayViewColorSpaceName(
                display_name, view_settings.view_transform
            )
            view_colorspace = config.getColorSpace(view_colorspace_name) if view_colorspace_name else None

            lt = ocio.LookTransform()
            lt.setSrc(source_colorspace)
            # Match Blender's create_ocio_display_transform():
            # - source/blender/imbuf/opencolorio/intern/libocio/libocio_display_processor.cc
            #   `create_ocio_display_transform()`
            # For data views, Blender skips the color-space conversion around the look.
            if view_colorspace is not None and hasattr(view_colorspace, "isData") and view_colorspace.isData():
                lt.setDst(source_colorspace)
            elif look_output:
                lt.setDst(look_output)
                source_colorspace = look_output
            else:
                lt.setDst(source_colorspace)
            lt.setLooks(look_name)
            group.appendTransform(lt)
            use_look = bool(look_output)
        except Exception as exc:
            _log(f"Skipping OCIO look '{look_name}': {exc}")

    dvt = ocio.DisplayViewTransform()
    dvt.setSrc(source_colorspace)
    dvt.setDisplay(display_name)
    dvt.setView(view_settings.view_transform)
    if hasattr(dvt, "setLooksBypass"):
        dvt.setLooksBypass(use_look)
    group.appendTransform(dvt)

    gamma = float(getattr(view_settings, "gamma", 1.0))
    if abs(gamma - 1.0) > 1e-6:
        exponent = ocio.ExponentTransform()
        # Blender internally passes exponent = 1 / gamma to the display processor.
        # Blender references:
        # - source/blender/imbuf/intern/colormanagement.cc
        #   IMB_colormanagement_setup_glsl_draw(): display_parameters.exponent = 1.0f / gamma
        # - source/blender/imbuf/intern/colormanagement.cc
        #   get_display_buffer_processor(): display_parameters.exponent = 1.0f / gamma
        # - source/blender/imbuf/opencolorio/intern/libocio/libocio_display_processor.cc
        #   create_ocio_display_processor(): et->setValue(display_parameters.exponent)
        exp = 1.0 / max(gamma, 1e-6)
        exponent.setValue((exp, exp, exp, 1.0))
        group.appendTransform(exponent)

    # Blender's display processor can optionally append display_as_extended_srgb()
    # when writing to its own graphics buffer:
    # - source/blender/imbuf/opencolorio/intern/libocio/libocio_display_processor.cc
    #   `create_ocio_display_processor()`
    # - source/blender/imbuf/opencolorio/intern/libocio/libocio_display_processor.cc
    #   `display_as_extended_srgb()`
    # Ignis already presents through its own Vulkan/OpenGL interop quad, so baking
    # that extra graphics-buffer emulation here over-encodes the result.

    return config.getProcessor(group).getDefaultCPUProcessor()


def _bake_view_transform_lut(scene):
    """Bake Blender's exact SDR display transform into Runtime_LUT.cube.

    The LUT includes:
    - RGB curves
    - exposure
    - white balance
    - working-space-aware OCIO display/view/look
    - gamma

    Blender references:
    - source/blender/editors/interface/templates/interface_template_color_management.cc
      `template_colormanaged_view_settings()`
    - source/blender/imbuf/opencolorio/shaders/gpu_shader_display_transform_frag.glsl
      `OCIO_ProcessColor()`
    - source/blender/imbuf/opencolorio/intern/libocio/libocio_display_processor.cc
      `create_ocio_display_processor()`
    - source/blender/makesrna/intern/rna_main.cc
      `BlendFileColorspace.working_space[_interop_id]`
    """
    global _ignis_cm_lut_signature, _ignis_cm_lut_valid

    import PyOpenColorIO as ocio

    view_settings = scene.view_settings
    display_name = scene.display_settings.display_device
    blend_colorspace = getattr(bpy.data, "colorspace", None)
    working_space = getattr(blend_colorspace, "working_space", "")
    working_space_interop_id = getattr(blend_colorspace, "working_space_interop_id", "")
    use_curves = bool(getattr(view_settings, "use_curve_mapping", False))
    curve_sig = _curve_mapping_signature(view_settings.curve_mapping) if use_curves else None

    signature = (
        display_name,
        view_settings.view_transform,
        getattr(view_settings, "look", ""),
        round(float(view_settings.exposure), 7),
        round(float(getattr(view_settings, "gamma", 1.0)), 7),
        bool(getattr(view_settings, "use_white_balance", False)),
        tuple(round(float(v), 7) for v in getattr(view_settings, "white_balance_whitepoint", (1.0, 1.0, 1.0))),
        use_curves,
        curve_sig,
        working_space,
        working_space_interop_id,
    )

    if _ignis_cm_lut_valid and signature == _ignis_cm_lut_signature:
        return True

    config = ocio.GetCurrentConfig()
    scene_linear_matrix = _build_scene_linear_matrix(config, view_settings)
    cpu = _build_display_processor(config, display_name, view_settings)

    LUT_SIZE = 33
    LOG_MIN = -12.47393
    LOG_MAX = 12.52607
    LOG_RANGE = LOG_MAX - LOG_MIN

    curve_mapping = view_settings.curve_mapping if use_curves else None

    _log(
        "Baking Blender runtime LUT (in-memory): "
        f"display='{display_name}' view='{view_settings.view_transform}' look='{view_settings.look}' "
        f"working='{working_space}' interop='{working_space_interop_id}'"
    )

    try:
        lut_rgb = []
        for b in range(LUT_SIZE):
            for g in range(LUT_SIZE):
                for r in range(LUT_SIZE):
                    encoded = np.array(
                        (
                            2.0 ** ((r / (LUT_SIZE - 1)) * LOG_RANGE + LOG_MIN),
                            2.0 ** ((g / (LUT_SIZE - 1)) * LOG_RANGE + LOG_MIN),
                            2.0 ** ((b / (LUT_SIZE - 1)) * LOG_RANGE + LOG_MIN),
                        ),
                        dtype=np.float64,
                    )
                    if curve_mapping is not None:
                        encoded = _apply_curve_mapping_rgb(curve_mapping, encoded)
                    encoded = scene_linear_matrix @ encoded
                    try:
                        result = cpu.applyRGB(encoded.tolist())
                    except Exception:
                        result = (0.0, 0.0, 0.0)
                    lut_rgb.append(max(0.0, min(1.0, float(result[0]))))
                    lut_rgb.append(max(0.0, min(1.0, float(result[1]))))
                    lut_rgb.append(max(0.0, min(1.0, float(result[2]))))

        from . import dll_wrapper
        if not dll_wrapper.upload_lut(lut_rgb, LUT_SIZE):
            _ignis_cm_lut_valid = False
            _ignis_cm_lut_signature = None
            _log("WARNING: ignis_upload_lut failed")
            return False
    except Exception:
        _ignis_cm_lut_valid = False
        _ignis_cm_lut_signature = None
        raise

    _ignis_cm_lut_signature = signature
    _ignis_cm_lut_valid = True
    _log(f"LUT baked in-memory ({LUT_SIZE}^3)")
    return True


_packed_shader = None
_packed_batch = None


def _display_shader():
    """Unpack RGB8 from one 32-bit texel. Filter colors after decoding."""
    global _packed_shader
    if _packed_shader is None:
        interface = gpu.types.GPUStageInterfaceInfo("ignis_display")
        interface.smooth('VEC2', "uv")
        info = gpu.types.GPUShaderCreateInfo()
        info.vertex_in(0, 'VEC2', "pos")
        info.vertex_in(1, 'VEC2', "texCoord")
        info.vertex_out(interface)
        info.fragment_out(0, 'VEC4', "fragColor")
        info.sampler(0, 'FLOAT_2D', "frameTex")
        info.vertex_source("""
            void main() {
                uv = texCoord;
                gl_Position = vec4(pos * 2.0 - 1.0, 0.0, 1.0);
            }
        """)
        info.fragment_source("""
            vec3 readRGB(ivec2 p, ivec2 extent) {
                float raw = texelFetch(frameTex, clamp(p, ivec2(0), extent - 1), 0).r;
                return unpackUnorm4x8(floatBitsToUint(raw)).rgb;
            }
            void main() {
                ivec2 extent = textureSize(frameTex, 0);
                vec2 pixel = uv * vec2(extent) - 0.5;
                ivec2 p = ivec2(floor(pixel));
                vec2 f = fract(pixel);
                vec3 top = mix(readRGB(p, extent), readRGB(p + ivec2(1, 0), extent), f.x);
                vec3 bottom = mix(readRGB(p + ivec2(0, 1), extent),
                                  readRGB(p + ivec2(1, 1), extent), f.x);
                fragColor = vec4(mix(top, bottom, f.y), 1.0);
            }
        """)
        _packed_shader = gpu.shader.create_from_info(info)
    return _packed_shader


def _draw_texture_flipped(texture, w, h):
    """Present display-ready pixels with a vertical flip in the active viewport."""
    global _packed_batch
    gpu.state.blend_set('NONE')
    gpu.state.depth_test_set('NONE')
    gpu.state.depth_mask_set(False)

    shader = _display_shader()
    if _packed_batch is None:
        _packed_batch = batch_for_shader(
            shader, 'TRI_STRIP',
            {
                "pos": ((0, 0), (1, 0), (0, 1), (1, 1)),
                "texCoord": ((0, 1), (1, 1), (0, 0), (1, 0)),
            },
        )
    shader.bind()
    shader.uniform_sampler("frameTex", texture)
    _packed_batch.draw(shader)


# ── Module-level state — survives engine instance recreation ──
_ignis_initialized = False
_ignis_width = 0
_ignis_height = 0
_ignis_blas_handles = {}       # mesh_key -> BLAS handle
_ignis_obj_to_mesh = {}        # obj.name -> mesh_key (for BLAS lookup by object name)
_ignis_known_objects = set()   # ALL obj.names seen during initial load (including skipped)
_ignis_hidden_objects = set()  # obj.names in hidden collections (skip in sync)
_ignis_byte_buffer = None      # NumPy buffer for RGBA8 readback
_ignis_gpu_texture = None      # Most recent display texture
_ignis_frame_index = 0         # continuous frame counter
_ignis_tex_manager = None      # Texture manager handle (opaque void*)
_motion = realtime.Motion()
_ignis_hair_frand_tables = None
_ignis_hair_frand_cache = {}
_ignis_disable_tonemap_test = False


def _get_hair_frand_scrambled(psys_seed):
    """Cache Blender-exact particle RNG tables per particle-system seed."""
    global _ignis_hair_frand_tables, _ignis_hair_frand_cache

    psys_seed = int(psys_seed)
    cached = _ignis_hair_frand_cache.get(psys_seed)
    if cached is not None:
        return cached

    from . import blender_rng

    if _ignis_hair_frand_tables is None:
        _ignis_hair_frand_tables = blender_rng.generate_psys_frand_tables()

    scrambled = blender_rng.generate_scrambled_table(_ignis_hair_frand_tables, psys_seed)
    if len(_ignis_hair_frand_cache) >= 64:
        _ignis_hair_frand_cache.clear()
    _ignis_hair_frand_cache[psys_seed] = scrambled
    return scrambled


def _capture_restart_config(scene):
    """Capture the subset of settings that require a renderer restart."""
    try:
        props = scene.ignis_rt
        dlss, limit = realtime.display_settings(props)
        return {
            "dlss_quality": dlss,
            "display_limit": limit,
            "use_wavefront": bool(props.use_wavefront),
        }
    except Exception:
        return {}

# ── Incremental update flags (Cycles-style) ──
_ignis_full_dirty = True       # need full scene upload (meshes + materials + TLAS)
_ignis_materials_dirty = False  # need materials-only re-upload (property tweak)
_ignis_objects_dirty = False   # need FULL transform sync (Scene change, add/remove)
_ignis_changed_objects = set() # names of individual objects whose transforms changed
_ignis_cached_tlas = []        # [(mesh_key, obj_key, transform), ...] from last full sync
_ignis_objkey_to_tlas = {}     # obj_key → [indices into _ignis_cached_tlas]
# Hierarchy cache: parent Empty → child instances (avoids depsgraph iteration)
_ignis_parent_groups = {}      # parent_name → {"indices": np.array(uint32), "relative": np.array(N,4,4)}
_ignis_direct_objects = {}     # obj_name → tlas_idx (single direct objects)
_ignis_deformed_meshes = set() # obj_keys whose mesh geometry changed (for BLAS refit)
_ignis_mesh_to_objkeys = {}    # mesh.data.name → [obj_keys] for deformation lookup
_ignis_mesh_signatures = {}    # obj_key → last successfully uploaded deformation
_ignis_instance_count = 0      # mesh instance count after last sync
_ignis_frames_since_sync = 0   # frames without any transform sync (for periodic validation)
_ignis_texture_bindings = ()   # ordered immutable keys for material textures on the GPU
_lighting_dirty = True
_last_lights = None
_last_sun = None
_restart_requested = False
_last_scene = None
_ignis_hdri_sun = None         # sun extracted from HDRI (used as fallback when no SUN light)
_ignis_mat_name_to_index = {}  # persistent material name→index mapping for incremental uploads
_ignis_last_draw_time = 0.0    # perf_counter of last view_draw (detect pause/resume)
_ignis_init_config = {}        # settings snapshot at init time (detect restart-worthy changes)
_ignis_cm_lut_signature = None # cached Blender color-management signature for Runtime_LUT.cube
_ignis_cm_lut_valid = False    # exact OCIO LUT bake status for DLSS/DLAA path

# ── Staged loading state machine ──
LOAD_IDLE = 0          # no loading in progress
LOAD_FADEIN = -1       # show loading screen fade-in (no work yet)
LOAD_INIT = 1          # initialize renderer
LOAD_EXPORT = 2        # export meshes from depsgraph (CPU)
LOAD_MESHES = 3        # upload meshes to GPU (batched)
LOAD_MATERIALS = 4     # upload materials + textures
LOAD_MATIDS = 5        # assign per-primitive material IDs
LOAD_TLAS = 6          # build acceleration structure
LOAD_FINALIZE = 7      # final setup (sun, etc.)
LOAD_TEX_UPLOAD = 8    # upload textures one-at-a-time to GPU (smooth spinner)

FADEIN_DURATION = 0.12  # seconds to show loading screen before starting work

_load_stage = LOAD_IDLE
_load_start_time = 0.0
_load_status = ""
_load_error = ""
_initializing = None
_pending_area = 0
_display_hz = None
_ignis_rendering = False  # guard flag: True while render_frame+draw_gl are in-flight
_load_progress = 0.0   # 0.0-1.0
# Cached data between stages
_load_unique_meshes = None
_load_scene_instances = None
_load_mesh_keys = []
_load_mesh_idx = 0
_load_materials_data = None
_load_mat_name_to_index = None
_load_textures_list = None
_load_obj_to_mesh_key = None
_load_depsgraph = None
_load_tex_idx = 0


from . import loading_screen


def _refresh_rate():
    global _display_hz
    if _display_hz is None:
        user, gdi = ctypes.windll.user32, ctypes.windll.gdi32
        user.GetDC.restype = ctypes.c_void_p
        dc = ctypes.c_void_p(user.GetDC(None))
        try:
            rate = gdi.GetDeviceCaps(dc, 116) if dc.value else 0  # VREFRESH
            _display_hz = rate if rate > 1 else 60
        finally:
            if dc.value:
                user.ReleaseDC(None, dc)
    return _display_hz


def _delayed_redraw():
    # Do not keep a RenderEngine, Blender context or Area alive in the timer.
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == 'VIEW_3D' and area.as_pointer() == _pending_area:
                area.tag_redraw()
                return None


def _request_frame(renderer, context, props, start):
    global _pending_area
    limit = _refresh_rate() if props.vsync else props.fps_limit
    delay = 1.0 / limit - (time.perf_counter() - start) if limit else 0
    if delay < 0.001:
        renderer.tag_redraw()
    elif not bpy.app.timers.is_registered(_delayed_redraw):
        _pending_area = context.area.as_pointer()
        bpy.app.timers.register(_delayed_redraw, first_interval=delay)


@bpy.app.handlers.persistent
def _on_undo_redo(scene, depsgraph=None):
    """Force full transform sync after undo/redo."""
    global _ignis_objects_dirty, _lighting_dirty
    _ignis_objects_dirty = _lighting_dirty = True


def _note_object(update):
    """A light edit must not fall through to a full geometry rebuild."""
    global _lighting_dirty
    obj = update.id
    if obj.type == 'LIGHT':
        _lighting_dirty = True
    if obj.type == 'MESH' or obj.name in _ignis_parent_groups:
        if update.is_updated_transform or obj.name not in _ignis_known_objects:
            _ignis_changed_objects.add(obj.name)
        # A material slider also tags the object as geometry + shading.
        # Actual mesh changes are reported separately by the Mesh update.
        if (update.is_updated_geometry and not update.is_updated_shading
                and obj.name in _ignis_blas_handles):
            _ignis_deformed_meshes.add(obj.name)


def _sync_lighting(depsgraph):
    """Rebuild light data on depsgraph changes only. Keep the tree on the GPU."""
    global _lighting_dirty, _last_sun, _last_lights
    if not _lighting_dirty:
        return False
    sun = scene_export.export_sun(depsgraph)
    if sun["sun_intensity"] <= 0.0 and _ignis_hdri_sun:
        sun = _ignis_hdri_sun
    lights = tuple(scene_export.export_lights(depsgraph))
    changed = sun != _last_sun or lights != _last_lights
    if sun != _last_sun:
        for key in ("sun_elevation", "sun_azimuth", "sun_intensity"):
            dll_wrapper.set_float(key, sun[key])
        for name, value in zip("rgb", sun.get("sun_color", (1.0, 1.0, 1.0))):
            dll_wrapper.set_float("sun_color_" + name, value)
        for key, default in (("sun_size", 0.009512), ("sun_disc_intensity", 1.0),
                             ("air_density", 1.0), ("dust_density", 1.0),
                             ("ozone_density", 1.0), ("altitude", 0.0)):
            dll_wrapper.set_float(key, sun.get(key, default))
        _last_sun = dict(sun)
    if lights != _last_lights:
        dll_wrapper.upload_lights(lights, len(lights) // 16)
        _last_lights = lights
    _lighting_dirty = False
    return changed


@bpy.app.handlers.persistent
def _on_depsgraph_update(scene, depsgraph=None):
    """Catch ALL depsgraph changes including modifier property edits.
    Blender doesn't always call RenderEngine.view_update for these."""
    global _ignis_deformed_meshes, _ignis_changed_objects, _lighting_dirty
    if _load_stage != LOAD_IDLE or not _ignis_initialized:
        return
    if not depsgraph:
        return
    _needs_redraw = False
    for update in depsgraph.updates:
        uid = update.id
        if isinstance(uid, bpy.types.Object):
            _note_object(update)
            _needs_redraw |= uid.name in _ignis_deformed_meshes
        elif isinstance(uid, (bpy.types.Light, bpy.types.World, bpy.types.Collection, bpy.types.Scene)):
            _lighting_dirty = True
        elif isinstance(uid, bpy.types.Mesh) and update.is_updated_geometry:
            obj_keys = _ignis_mesh_to_objkeys.get(uid.name)
            if obj_keys:
                for ok in obj_keys:
                    if ok in _ignis_blas_handles:
                        _ignis_deformed_meshes.add(ok)
                        _needs_redraw = True
    # Force viewport redraw so view_draw processes the deformation
    if _needs_redraw:
        for window in bpy.context.window_manager.windows:
            for area in window.screen.areas:
                if area.type == 'VIEW_3D':
                    area.tag_redraw()


def _ignis_shutdown():
    global _ignis_initialized, _ignis_width, _ignis_height
    global _ignis_blas_handles, _ignis_byte_buffer
    global _ignis_gpu_texture, _ignis_tex_manager
    global _ignis_frame_index, _ignis_full_dirty, _ignis_materials_dirty, _ignis_objects_dirty
    global _ignis_changed_objects, _ignis_cached_tlas, _ignis_objkey_to_tlas
    global _ignis_instance_count
    global _motion, _packed_shader, _packed_batch
    global _load_stage, _ignis_last_draw_time
    global _ignis_cm_lut_signature, _ignis_cm_lut_valid
    global _ignis_rendering
    global _initializing, _load_error
    _load_error = ""
    if _initializing is not None:
        thread, result = _initializing
        thread.join()
        _initializing = None
        _ignis_initialized = result["ok"]
        _load_stage = LOAD_IDLE
    if bpy.app.timers.is_registered(_delayed_redraw):
        bpy.app.timers.unregister(_delayed_redraw)
    # Wait for any in-flight render to complete before destroying
    _wait_count = 0
    while _ignis_rendering and _wait_count < 100:
        import time as _tw
        _tw.sleep(0.01)
        _wait_count += 1
    if _ignis_initialized:
        _log("ignis_destroy()")
        if _ignis_tex_manager is not None:
            dll_wrapper.destroy_texture_manager(_ignis_tex_manager)
            _ignis_tex_manager = None
        dll_wrapper.destroy()
        _ignis_initialized = False
        _ignis_width = 0
        _ignis_height = 0
        _ignis_blas_handles = {}
        _ignis_byte_buffer = None
        _ignis_gpu_texture = None
        _ignis_frame_index = 0
        _ignis_full_dirty = True
        _ignis_materials_dirty = False
        _ignis_objects_dirty = False
        _ignis_changed_objects = set()
        _ignis_cached_tlas = []
        _ignis_objkey_to_tlas = {}
        _ignis_instance_count = 0
        _ignis_cm_lut_signature = None
        _ignis_cm_lut_valid = False
        _motion = realtime.Motion()
        _packed_batch = _packed_shader = None
        from . import perf_overlay
        perf_overlay.reset()
        _load_stage = LOAD_IDLE
        _ignis_last_draw_time = 0.0


class IgnisRenderEngine(bpy.types.RenderEngine):
    bl_idname = "IGNIS_RT"
    bl_label = "Ignis RT"
    bl_use_preview = False
    bl_use_eevee_viewport = True
    bl_use_gpu_context = True
    bl_use_shading_nodes_custom = False  # Use standard Blender shader nodes (Principled BSDF etc.)

    # ------------------------------------------------------------------
    # Init
    # ------------------------------------------------------------------

    def _begin_staged_load(self, depsgraph):
        """Start the staged loading pipeline."""
        global _load_stage, _load_start_time, _load_status, _load_progress
        global _load_unique_meshes, _load_scene_instances, _load_mesh_keys, _load_mesh_idx
        global _load_materials_data, _load_mat_name_to_index, _load_textures_list, _load_obj_to_mesh_key, _load_hidden
        global _load_depsgraph
        global _ignis_blas_handles

        _load_stage = LOAD_EXPORT
        _load_start_time = time.perf_counter()
        _load_status = "Preparing scene..."
        _load_progress = 0.0
        _load_unique_meshes = None
        _load_scene_instances = None
        _load_mesh_keys = []
        _load_mesh_idx = 0
        _load_materials_data = None
        _load_mat_name_to_index = None
        _load_textures_list = None
        _ignis_blas_handles = {}
        # ClearGeometry waits for outstanding GPU work. TextureManager::Shutdown
        # destroys images immediately, so it must run after that wait.
        dll_wrapper.clear_geometry()
        global _ignis_tex_manager
        if _ignis_tex_manager is not None:
            try:
                dll_wrapper.destroy_texture_manager(_ignis_tex_manager)
            except Exception:
                pass
            _ignis_tex_manager = None
        _log("Staged load: BEGIN")

    def _tick_staged_load(self, depsgraph):
        """Process one stage of loading. Returns True when complete."""
        import math
        global _load_stage, _load_status, _load_progress
        global _load_unique_meshes, _load_scene_instances, _load_mesh_keys, _load_mesh_idx
        global _load_materials_data, _load_mat_name_to_index, _load_textures_list, _load_obj_to_mesh_key, _load_hidden
        global _load_tex_idx
        global _ignis_init_config, _last_scene, _last_lights, _last_sun, _lighting_dirty, _motion
        global _ignis_initialized, _ignis_width, _ignis_height
        global _ignis_byte_buffer
        global _ignis_blas_handles, _ignis_frame_index
        global _ignis_full_dirty, _ignis_materials_dirty, _ignis_objects_dirty
        global _ignis_changed_objects, _ignis_cached_tlas, _ignis_objkey_to_tlas
        global _ignis_instance_count, _ignis_tex_manager, _ignis_last_draw_time
        global _ignis_texture_bindings

        # Yield frame: skip one frame of work to let the spinner animate
        if hasattr(self, '_load_yield') and self._load_yield:
            self._load_yield = False
            return False

        if _load_stage == LOAD_FADEIN:
            # ── Fade-in phase: just show loading screen, no work yet ──
            _load_status = ""
            _load_progress = 0.0
            elapsed = time.perf_counter() - _load_start_time
            if elapsed >= FADEIN_DURATION:
                if not _ignis_initialized:
                    # Show "Initializing" text for 1 frame before blocking
                    _load_status = "Initializing renderer..."
                    _load_stage = LOAD_INIT
                else:
                    _load_stage = LOAD_EXPORT
            return False

        elif _load_stage == LOAD_INIT:
            # ── Stage 0: Vulkan init in background thread (spinner stays smooth) ──
            import threading

            global _initializing
            if _initializing is None:
                # First call: load DLL + configure on main thread, then start worker
                _load_status = "Initializing renderer..."
                _load_progress = 0.01
                if not dll_wrapper.load():
                    raise RuntimeError("Unable to load ignis_rt.dll")
                from . import get_log_path, get_base_path
                dll_wrapper.set_log_path(get_log_path())
                dll_wrapper.set_base_path(get_base_path())
                dll_wrapper.set_int("shader_mode", 1)
                dll_wrapper.set_int("dlss_enabled", 1)
                dll_wrapper.set_int("dlss_rr_enabled", 1)
                # The LUT can only be uploaded after the renderer exists.
                props = bpy.context.scene.ignis_rt
                _ignis_init_config = _capture_restart_config(bpy.context.scene)
                dlss, limit = realtime.display_settings(props)
                dll_wrapper.set_int("dlss_quality", dlss)
                dll_wrapper.set_int("spp", props.samples_per_pixel)
                dll_wrapper.set_int("use_wavefront", int(props.use_wavefront))
                w, h = realtime.display_size(self._last_w, self._last_h, limit)
                # Blender can replace the RenderEngine while switching shading.
                # Never access RNA or an engine instance on the worker thread.
                result = {"size": (w, h), "ok": False}

                def _worker():
                    try:
                        result["ok"] = dll_wrapper.create(w, h)
                    except Exception as e:
                        result["error"] = str(e)

                thread = threading.Thread(target=_worker, daemon=True)
                thread.start()
                _initializing = thread, result
                return False

            # Poll thread
            thread, result = _initializing
            if thread.is_alive():
                _load_status = "Initializing renderer..."
                _load_progress = 0.03
                return False  # spinner keeps spinning

            # Thread complete
            thread.join()
            _initializing = None
            w, h = result["size"]
            if not result["ok"]:
                _log(f"ERROR: ignis_create failed: {result.get('error', 'check native log')}")
                _load_stage = LOAD_IDLE
                return True

            # Finalize Python-side state
            _ignis_initialized = True
            _ignis_width = w
            _ignis_height = h
            _ignis_frame_index = 0
            _ignis_blas_handles = {}
            _ignis_full_dirty = True
            _ignis_materials_dirty = False
            _ignis_objects_dirty = False
            _ignis_changed_objects = set()
            _ignis_cached_tlas = []
            _ignis_objkey_to_tlas = {}
            # The OpenGL path needs no full-frame host buffers. Readback
            # allocates its byte array on demand if interop is unavailable.
            _ignis_byte_buffer = None
            _log("Init complete (background thread)")
            _load_stage = LOAD_EXPORT
            self._load_yield = True
            return False

        elif _load_stage == LOAD_EXPORT:
            # ── Stage 1: Export ALL meshes + instances from depsgraph ──
            _ignis_mesh_signatures.clear()
            _ignis_deformed_meshes.clear()
            # This extracts geometry from Blender (CPU-bound, requires GIL)
            _load_status = "Exporting geometry..."
            _load_progress = 0.05
            try:
                t0 = time.perf_counter()
                _load_unique_meshes, _load_scene_instances, _load_obj_to_mesh_key, _load_hidden = scene_export.export_meshes(depsgraph)
                _load_mesh_keys = list(_load_unique_meshes.keys())
                _load_mesh_idx = 0
                total_tris = sum(m.get("tri_count", 0) for m in _load_unique_meshes.values())
                total_verts = sum(m.get("vertex_count", 0) for m in _load_unique_meshes.values())
                dt = time.perf_counter() - t0
                _log(f"Stage EXPORT: {len(_load_mesh_keys)} meshes, "
                     f"{total_tris:,} tris, {total_verts:,} verts, "
                     f"{len(_load_scene_instances)} inst -- {dt:.2f}s")
            except Exception:
                _log_exception("LOAD_EXPORT")
                _load_stage = LOAD_IDLE
                return True
            _load_stage = LOAD_MESHES
            self._load_yield = True  # breathe after export
            return False

        elif _load_stage == LOAD_MESHES:
            # ── Stage 2: Upload meshes to GPU in batches ──
            # Each batch: BLAS build + attribute upload (GPU-bound).
            # Use a small time budget instead of a fixed 1-mesh batch so the
            # staged load stays responsive without dragging total load time.
            total = len(_load_mesh_keys)
            batch_start = _load_mesh_idx
            batch_budget_sec = 0.050 if total > 8 else 0.100
            batch_max_items = 8
            batch_t0 = time.perf_counter()

            while _load_mesh_idx < total and (_load_mesh_idx - batch_start) < batch_max_items:
                i = _load_mesh_idx
                mesh_key = _load_mesh_keys[i]
                m = _load_unique_meshes[mesh_key]
                try:
                    if m.get("gpu_hair"):
                        # ── GPU hair generation ──
                        try:
                            hair_t0 = time.perf_counter()
                            child_nbr = max(int(m.get("child_nbr", 0)), 0)
                            render_parents = bool(m.get("use_parent_particles", False) or child_nbr == 0)
                            precomputed_strands = bool(m.get("precomputed_strands", False))
                            n_p = m["n_parents"]
                            avg_sp = float(m.get("avg_spacing", 0.01))
                            n_ev = m.get("n_emitter_verts", 0)
                            n_et = m.get("n_emitter_tris", 0)
                            _log(f"  GPU hair: {n_p} strands, {m['n_keys']} keys, {child_nbr} generated children, "
                                 f"render_parents={render_parents}, emitter={n_ev}v/{n_et}t")
                            _psys_seed = m.get("blender_seed", 0)
                            _frand_scrambled = None
                            if child_nbr > 0 and not precomputed_strands:
                                _frand_scrambled = _get_hair_frand_scrambled(_psys_seed)
                            blas = dll_wrapper.generate_hair_gpu(
                                m["parent_keys"], n_p, m["n_keys"], child_nbr,
                                emitter_verts=m.get("emitter_verts"),
                                n_emitter_verts=n_ev,
                                emitter_tris=m.get("emitter_tris"),
                                n_emitter_tris=n_et,
                                emitter_cdf=m.get("emitter_cdf"),
                                root_radius=m["root_radius"],
                                tip_factor=m["tip_factor"],
                                clump_noise_size=m.get("clump_noise_size", 1.0),
                                child_roundness=m.get("child_roundness", 0.0),
                                child_length=m.get("child_length", 1.0),
                                avg_spacing=m.get("avg_spacing", avg_sp),
                                kink_amplitude=m.get("kink_amplitude", 0.0),
                                kink_frequency=m.get("kink_frequency", 2.0),
                                clump_factor=m.get("clump_factor", 0.0),
                                clump_shape=m.get("clump_shape", 0.0),
                                rough1=m.get("roughness_1", 0.0),
                                rough1_size=m.get("roughness_1_size", 1.0),
                                rough2=m.get("roughness_2", 0.0) * m.get("roughness_2_size", 1.0),
                                rough_end=m.get("roughness_endpoint", 0.0),
                                child_mode=m.get("child_mode", 0),
                                kink_shape=m.get("kink_shape", 0.0),
                                kink_flat=m.get("kink_flat", 0.0),
                                kink_amp_random=m.get("kink_amp_random", 0.0),
                                opaque_hair=m.get("opaque_hair", False),
                                child_size_random=m.get("child_size_random", 0.0),
                                use_parent_particles=render_parents,
                                precomputed_strands=precomputed_strands,
                                blender_seed=_psys_seed,
                                frand_table=_frand_scrambled)
                            if blas >= 0:
                                _ignis_blas_handles[mesh_key] = blas
                                # Compute tri count for material assignment.
                                total_children = n_p * child_nbr
                                if render_parents:
                                    total_children += n_p
                                if precomputed_strands:
                                    subdiv_points = m["n_keys"]
                                else:
                                    subdiv_points = (m["n_keys"] - 1) * 16 + 1 + 4  # + TIP_EXTRA
                                tris_per_child = (subdiv_points - 1) * 4
                                m["_gpu_tri_count"] = total_children * tris_per_child
                                _log(f"  GPU hair OK: '{mesh_key}' → BLAS {blas} ({m['_gpu_tri_count']} tris) in {time.perf_counter() - hair_t0:.2f}s")
                            else:
                                _log(f"  GPU hair FAILED: '{mesh_key}' returned {blas}")
                        except Exception:
                            _log_exception(f"GPU hair '{mesh_key}'")
                    else:
                        blas = dll_wrapper.upload_mesh(
                            m["positions"], m["vertex_count"],
                            m["indices"], m["index_count"],
                        )
                        if blas < 0:
                            _log(f"  FAILED upload_mesh: {mesh_key}")
                        else:
                            _ignis_blas_handles[mesh_key] = blas
                            dll_wrapper.upload_mesh_attributes(
                                blas, m["normals"], m["uvs"], m["vertex_count"],
                                m.get("vcols"),
                            )
                except Exception:
                    _log_exception(f"LOAD_MESHES uploading '{mesh_key}'")
                _load_mesh_idx += 1
                if (_load_mesh_idx - batch_start) >= 1 and (time.perf_counter() - batch_t0) >= batch_budget_sec:
                    break

            end = _load_mesh_idx
            _load_status = f"Building BVH... {end}/{total}"
            _load_progress = 0.1 + 0.4 * (end / max(total, 1))
            if _load_mesh_idx >= total:
                _log(f"Stage MESHES: {total} uploaded, {len(_ignis_blas_handles)} success")
                _load_stage = LOAD_MATERIALS
                self._load_yield = True  # breathe after mesh upload
            return False

        elif _load_stage == LOAD_MATERIALS:
            # ── Stage 3: Materials + textures (chunked for smooth spinner) ──
            # Sub-stage A: export materials from Blender (one-time)
            if _load_materials_data is None:
                _load_status = "Exporting materials..."
                _load_progress = 0.50
                try:
                    _load_materials_data, _load_mat_name_to_index, _load_textures_list = \
                        scene_export.export_materials(depsgraph, hidden_objects=_load_hidden)
                    _log(f"Stage MATERIALS: exporting {len(_load_mat_name_to_index)} materials, "
                         f"{len(_load_textures_list)} textures")
                    _load_tex_idx = 0
                    if _load_textures_list:
                        if _ignis_tex_manager is not None:
                            dll_wrapper.destroy_texture_manager(_ignis_tex_manager)
                            _ignis_tex_manager = None
                        _ignis_tex_manager = dll_wrapper.create_texture_manager()
                        if not _ignis_tex_manager:
                            raise RuntimeError("Unable to create the material texture manager")
                except Exception:
                    _log_exception("LOAD_MATERIALS export")
                    _load_stage = LOAD_IDLE
                    return True
                return False

            # Sub-stage B: extract + add textures one per frame
            if hasattr(self, '_load_tex_idx_done') and self._load_tex_idx_done:
                pass  # skip to material upload (no textures)
            elif _load_textures_list and _ignis_tex_manager:
                total_tex = len(_load_textures_list)
                if _load_tex_idx < total_tex:
                    ti = _load_tex_idx
                    tex_info = _load_textures_list[ti]
                    _load_status = f"Loading textures... {ti + 1}/{total_tex}"
                    _load_progress = 0.50 + 0.15 * ((ti + 1) / max(total_tex, 1))

                    # Extract pixel data from Blender (deferred from export_materials)
                    slot = -1
                    if scene_export.extract_texture_bytes(tex_info):
                        # ignis_texture_manager_add copies the data synchronously.
                        # Release our bytes here instead of retaining the entire scene.
                        data_np = np.frombuffer(tex_info.pop("data"), dtype=np.uint8)
                        slot = dll_wrapper.texture_manager_add(
                            _ignis_tex_manager,
                            tex_info["name"],
                            data_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                            data_np.nbytes,
                            tex_info["width"], tex_info["height"],
                            1, tex_info.get("dxgi_format", 0),
                        )
                    if slot < 0:
                        # Never let a failed image shift all subsequent indices.
                        _log(f"  Texture '{tex_info['name']}' unavailable, using white")
                        white = (ctypes.c_uint8 * 4)(255, 255, 255, 255)
                        slot = dll_wrapper.texture_manager_add(
                            _ignis_tex_manager, tex_info["name"], white, 4, 1, 1, 1, 28)
                    if slot != ti:
                        raise RuntimeError(f"Expected texture slot {ti}, received {slot}")

                    _load_tex_idx += 1
                    if _load_tex_idx < total_tex:
                        return False  # next texture next frame
                # All textures added → transition to per-frame GPU upload
                self._load_tex_idx_done = True
                _load_stage = LOAD_TEX_UPLOAD
                return False

            # No textures — go straight to material upload
            _load_status = "Uploading materials..."
            _load_progress = 0.68
            mat_count = max(len(_load_mat_name_to_index), 1)
            dll_wrapper.upload_materials(_load_materials_data, mat_count)
            _log(f"Stage MATERIALS: {mat_count} mat, {len(_load_textures_list)} tex")
            self._load_tex_idx_done = False
            _load_stage = LOAD_MATIDS
            return False

        elif _load_stage == LOAD_TEX_UPLOAD:
            # ── Stage 3b: Upload textures to GPU one-at-a-time (smooth spinner) ──
            if _ignis_tex_manager:
                pending = dll_wrapper.texture_manager_pending_count(_ignis_tex_manager)
                total_tex = len(_load_textures_list) if _load_textures_list else 0
                done_count = total_tex - pending

                if pending > 0:
                    _load_status = f"Uploading textures to GPU... {done_count + 1}/{total_tex}"
                    _load_progress = 0.55 + 0.13 * ((done_count + 1) / max(total_tex, 1))
                    dll_wrapper.texture_manager_upload_one(_ignis_tex_manager)
                    return False  # next frame uploads next texture

                # All uploaded — update descriptors
                dll_wrapper.update_texture_descriptors(_ignis_tex_manager)
                _log(f"  texture upload OK ({total_tex} textures)")

            # Upload material buffer
            _load_status = "Uploading materials..."
            _load_progress = 0.68
            mat_count = max(len(_load_mat_name_to_index), 1)
            dll_wrapper.upload_materials(_load_materials_data, mat_count)
            _log(f"Stage MATERIALS: {mat_count} mat, {len(_load_textures_list)} tex")
            self._load_tex_idx_done = False
            _load_stage = LOAD_MATIDS
            return False

        elif _load_stage == LOAD_MATIDS:
            # ── Stage 4: Per-primitive material IDs (chunked) ──
            # Build lookup on first call
            if not hasattr(self, '_matid_keys'):
                mesh_first_inst = {}
                for inst in _load_scene_instances:
                    if inst["mesh_key"] not in mesh_first_inst:
                        mesh_first_inst[inst["mesh_key"]] = inst
                self._matid_keys = list(_load_unique_meshes.keys())
                self._matid_first_inst = mesh_first_inst
                self._matid_idx = 0

            total = len(self._matid_keys)
            MATID_BATCH = 10  # 10 matID uploads per frame
            end = min(self._matid_idx + MATID_BATCH, total)
            _load_status = f"Assigning materials... {end}/{total}"
            _load_progress = 0.70 + 0.10 * (end / max(total, 1))

            try:
                for ki in range(self._matid_idx, end):
                    mesh_key = self._matid_keys[ki]
                    m = _load_unique_meshes[mesh_key]
                    if m.get("gpu_hair"):
                        # Assign material to all hair tris (single material from particle settings)
                        blas = _ignis_blas_handles.get(mesh_key)
                        tri_count = m.get("_gpu_tri_count", 0)
                        if blas is not None and tri_count > 0:
                            first_inst = self._matid_first_inst.get(mesh_key)
                            if first_inst:
                                slots = first_inst["material_slots"]
                                hair_mat_idx = m.get("mat_idx", 0)
                                if hair_mat_idx < len(slots) and slots[hair_mat_idx] is not None:
                                    mat = slots[hair_mat_idx]
                                    mat_key = f"{mat.library.filepath}:{mat.name}" if mat.library else mat.name
                                    global_idx = _load_mat_name_to_index.get(mat_key, 0)
                                else:
                                    global_idx = _load_mat_name_to_index.get('__ignis_default__', 0)
                                mat_ids = np.full(tri_count, global_idx, dtype=np.uint32)
                                dll_wrapper.upload_mesh_primitive_materials(blas, mat_ids, tri_count)
                                _log(f"  matIDs hair '{mesh_key}': blas={blas} {tri_count} tris → mat={global_idx}")
                        continue
                    blas = _ignis_blas_handles.get(mesh_key)
                    if blas is not None and m.get("tri_count", 0) > 0:
                        first_inst = self._matid_first_inst.get(mesh_key)
                        if first_inst is None:
                            continue
                        slots = first_inst["material_slots"]
                        n_slots = max(len(slots), 1)
                        default_idx = _load_mat_name_to_index.get('__ignis_default__', 0)
                        slot_to_global = np.full(n_slots, default_idx, dtype=np.uint32)
                        for i, mat in enumerate(slots):
                            if mat is not None:
                                mat_key = f"{mat.library.filepath}:{mat.name}" if mat.library else mat.name
                                if mat_key in _load_mat_name_to_index:
                                    slot_to_global[i] = _load_mat_name_to_index[mat_key]
                        tri_mats = np.asarray(m["tri_material_indices"], dtype=np.int32)
                        clamped = np.clip(tri_mats, 0, n_slots - 1)
                        global_ids = np.ascontiguousarray(slot_to_global[clamped], dtype=np.uint32)
                        dll_wrapper.upload_mesh_primitive_materials(blas, global_ids, m["tri_count"])
                        slot_names = [s.name if s else 'None' for s in slots]
                        _log(f"  matIDs '{mesh_key}': blas={blas} {m['tri_count']} tris, {n_slots} slots={slot_names} -> global={list(slot_to_global)}")
            except Exception:
                _log_exception("LOAD_MATIDS")
                _load_stage = LOAD_IDLE
                del self._matid_keys, self._matid_first_inst, self._matid_idx
                return True

            self._matid_idx = end
            if self._matid_idx < total:
                return False  # more to process

            _log("Stage MATIDS: done")
            del self._matid_keys, self._matid_first_inst, self._matid_idx
            _load_stage = LOAD_TLAS
            self._load_yield = True  # breathe after matIDs
            return False

        elif _load_stage == LOAD_TLAS:
            # ── Stage 5: Build TLAS + hierarchy cache ──
            _load_status = "Building acceleration structure..."
            _load_progress = 0.85
            global _ignis_parent_groups, _ignis_direct_objects
            try:
                if _load_scene_instances:
                    count = len(_load_scene_instances)
                    _log(f"Stage TLAS: building with {count} instances...")
                    InstanceArray = TLASInstance * count
                    tlas_arr = InstanceArray()
                    for i, inst in enumerate(_load_scene_instances):
                        blas_idx = _ignis_blas_handles.get(inst["mesh_key"], -1)
                        if blas_idx < 0:
                            _log(f"  WARNING: instance {i} mesh '{inst['mesh_key']}' has no BLAS, skipping")
                            blas_idx = 0
                        tlas_arr[i].blasIndex = blas_idx
                        for j in range(12):
                            tlas_arr[i].transform[j] = inst["transform_3x4"][j]
                        tlas_arr[i].customIndex = blas_idx
                        tlas_arr[i].mask = 0xFF
                    dll_wrapper.build_tlas(tlas_arr, count)

                    # ── Build hierarchy cache for O(1) transform updates ──
                    _ignis_parent_groups = {}
                    _ignis_direct_objects = {}
                    _parent_children = {}  # temp: parent_name → [(tlas_idx, relative_4x4)]
                    for i, inst in enumerate(_load_scene_instances):
                        parent_name = inst.get("parent_name")
                        if parent_name and inst.get("parent_matrix_bl") is not None:
                            # Collection instance: compute relative transform in VULKAN space
                            # Convert both to Vulkan coords first, then compute relative
                            parent_vk = scene_export.COORD_CONV @ inst["parent_matrix_bl"]
                            child_vk = scene_export.COORD_CONV @ inst["child_matrix_bl"]
                            relative_vk = np.linalg.inv(parent_vk) @ child_vk
                            _parent_children.setdefault(parent_name, []).append((i, relative_vk))
                        else:
                            obj_key = inst["mesh_key"]
                            if obj_key not in _ignis_direct_objects:
                                _ignis_direct_objects[obj_key] = i
                            # If same obj_key seen again, it becomes multi-instance → remove from direct
                            elif _ignis_direct_objects.get(obj_key) is not None:
                                _ignis_direct_objects[obj_key] = None

                    # Convert to numpy arrays for fast batch multiplication
                    for parent_name, children in _parent_children.items():
                        indices = np.array([c[0] for c in children], dtype=np.uint32)
                        relatives = np.array([c[1] for c in children], dtype=np.float32)
                        _ignis_parent_groups[parent_name] = {
                            "indices": indices,
                            "relative": relatives,  # shape (N, 4, 4)
                        }
                    # Clean up direct objects with None (multi-instance without parent)
                    _ignis_direct_objects = {k: v for k, v in _ignis_direct_objects.items() if v is not None}

                    # Build mesh.data.name → obj_keys mapping for deformation detection
                    global _ignis_mesh_to_objkeys
                    _ignis_mesh_to_objkeys = {}
                    for obj_key in _ignis_blas_handles:
                        try:
                            obj_ref = bpy.data.objects.get(obj_key)
                            if obj_ref and obj_ref.data:
                                _ignis_mesh_to_objkeys.setdefault(obj_ref.data.name, []).append(obj_key)
                        except Exception:
                            pass

                    n_parents = len(_ignis_parent_groups)
                    n_children = sum(len(g["indices"]) for g in _ignis_parent_groups.values())
                    n_direct = len(_ignis_direct_objects)
                    _log(f"Stage TLAS: {count} instances OK "
                         f"({n_parents} parent groups, {n_children} instanced, {n_direct} direct, "
                         f"{len(_ignis_mesh_to_objkeys)} mesh→obj)")
            except Exception:
                _log_exception("LOAD_TLAS")
                _load_stage = LOAD_IDLE
                return True
            _load_stage = LOAD_FINALIZE
            self._load_yield = True  # breathe after TLAS build
            return False

        elif _load_stage == LOAD_FINALIZE:
            # ── Stage 6: Sun + cleanup ──
            _load_status = "Finalizing..."
            _load_progress = 0.95

            # World HDRI environment map
            hdri_sun = None
            try:
                # The previous manager may have been destroyed on a binding change.
                dll_wrapper.set_int("hdri_tex_index", -1)
                hdri = scene_export.export_world_hdri(depsgraph)
                if hdri and "data" in hdri and len(_load_textures_list) >= scene_export.MAX_TEXTURE_DESCRIPTORS:
                    _log("Stage FINALIZE: No free texture descriptor for HDRI")
                elif hdri and "data" in hdri:
                    # HDRI environment texture
                    _log(f"Stage FINALIZE: HDRI '{hdri['name']}' {hdri['width']}x{hdri['height']}, strength={hdri['strength']:.2f}")
                    hdri_sun = hdri.get("extracted_sun")
                    if not _ignis_tex_manager:
                        _ignis_tex_manager = dll_wrapper.create_texture_manager()
                    if _ignis_tex_manager:
                        data_np = np.frombuffer(hdri["data"], dtype=np.uint8)
                        hdri_dxgi = hdri.get("dxgi_format", 0)
                        hdri_idx = dll_wrapper.texture_manager_add(
                            _ignis_tex_manager, hdri["name"],
                            data_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                            len(hdri["data"]), hdri["width"], hdri["height"], 1, hdri_dxgi)
                        if hdri_idx >= 0 and dll_wrapper.texture_manager_upload_all(_ignis_tex_manager):
                            dll_wrapper.update_texture_descriptors(_ignis_tex_manager)
                            dll_wrapper.set_int("hdri_tex_index", hdri_idx)
                            dll_wrapper.set_float("hdri_strength", hdri["strength"])
                            _log(f"Stage FINALIZE: HDRI uploaded as texture {hdri_idx}")
                        else:
                            _log("Stage FINALIZE: HDRI texture upload failed")
                    else:
                        _log("Stage FINALIZE: No texture manager for HDRI")
                elif hdri and "bg_color" in hdri:
                    # No HDRI texture — use Background node color as sky fallback
                    c = hdri["bg_color"]
                    s = hdri["bg_strength"]
                    dll_wrapper.set_int("hdri_tex_index", -1)
                    dll_wrapper.set_float("world_bg_r", c[0] * s)
                    dll_wrapper.set_float("world_bg_g", c[1] * s)
                    dll_wrapper.set_float("world_bg_b", c[2] * s)
                    _log(f"Stage FINALIZE: World background color=({c[0]:.3f},{c[1]:.3f},{c[2]:.3f}) strength={s:.2f}")
                else:
                    dll_wrapper.set_int("hdri_tex_index", -1)
            except Exception:
                _log_exception("FINALIZE HDRI")

            global _ignis_hdri_sun
            _ignis_hdri_sun = None
            if hdri_sun:
                _ignis_hdri_sun = dict(hdri_sun)
                _ignis_hdri_sun["sun_intensity"] *= hdri.get("strength", 1.0)
            _last_sun = _last_lights = None
            _lighting_dirty = True
            _sync_lighting(depsgraph)

            # Compute scene AABB for early sky-ray rejection
            try:
                if _load_scene_instances:
                    aabb_min = [math.inf, math.inf, math.inf]
                    aabb_max = [-math.inf, -math.inf, -math.inf]
                    for inst in _load_scene_instances:
                        t = inst["transform_3x4"]
                        px, py, pz = t[3], t[7], t[11]
                        for i in range(3):
                            aabb_min[i] = min(aabb_min[i], [px, py, pz][i])
                            aabb_max[i] = max(aabb_max[i], [px, py, pz][i])
                    pad = 20.0
                    for i in range(3):
                        aabb_min[i] -= pad
                        aabb_max[i] += pad
                    dll_wrapper.set_float("scene_aabb_min_x", aabb_min[0])
                    dll_wrapper.set_float("scene_aabb_min_y", aabb_min[1])
                    dll_wrapper.set_float("scene_aabb_min_z", aabb_min[2])
                    dll_wrapper.set_float("scene_aabb_max_x", aabb_max[0])
                    dll_wrapper.set_float("scene_aabb_max_y", aabb_max[1])
                    dll_wrapper.set_float("scene_aabb_max_z", aabb_max[2])
                    _log(f"Stage FINALIZE: scene AABB [{aabb_min[0]:.1f},{aabb_min[1]:.1f},{aabb_min[2]:.1f}] -> [{aabb_max[0]:.1f},{aabb_max[1]:.1f},{aabb_max[2]:.1f}]")
            except Exception:
                _log_exception("FINALIZE AABB")

            # Emissive triangles for MIS — use already-exported mesh data to avoid
            # re-evaluating meshes (which hangs on 7M+ tri scenes)
            try:
                emissive_data = scene_export.export_emissive_triangles_fast(
                    depsgraph, _load_unique_meshes, _load_scene_instances, _load_mat_name_to_index)
                n_emissive = len(emissive_data) // 16
                dll_wrapper.upload_emissive_triangles(emissive_data, n_emissive)
                _log(f"Stage FINALIZE: {n_emissive} emissive triangles uploaded")
            except Exception:
                _log_exception("FINALIZE emissive triangles")
                _log("Stage FINALIZE: emissive export failed, continuing without MIS")

            # Save material mapping and obj→mesh mapping for incremental updates
            global _ignis_mat_name_to_index, _ignis_obj_to_mesh, _ignis_known_objects, _ignis_hidden_objects
            _ignis_mat_name_to_index = dict(_load_mat_name_to_index)
            _ignis_texture_bindings = scene_export.texture_bindings(_load_textures_list)
            _ignis_obj_to_mesh = dict(_load_obj_to_mesh_key or {})
            # Record ALL object names seen — so transform sync knows what's "new" vs "pre-existing"
            _ignis_known_objects = set(_ignis_obj_to_mesh.keys()) | set(_ignis_blas_handles.keys())
            _ignis_hidden_objects = set(_load_hidden or ())
            _ignis_instance_count = len(_load_scene_instances or ())
            _load_unique_meshes = None
            _load_scene_instances = None
            _load_mesh_keys = []
            _load_materials_data = None
            _load_mat_name_to_index = None
            _load_textures_list = None
            _load_obj_to_mesh_key = None

            _ignis_full_dirty = False
            _ignis_materials_dirty = False
            _ignis_objects_dirty = False
            _ignis_changed_objects = set()
            _ignis_cached_tlas = []
            _ignis_objkey_to_tlas = {}
            _last_scene = depsgraph.scene.original.session_uid
            _motion = realtime.Motion()
            _ignis_frame_index = 0
            _ignis_last_draw_time = time.perf_counter()

            dt = time.perf_counter() - _load_start_time
            _log(f" Staged load: COMPLETE ({dt:.2f}s total)")
            _load_stage = LOAD_IDLE
            _load_progress = 1.0
            loading_screen.begin_fadeout()  # start fade-out transition to render
            return True

        return True  # unknown stage = done

    # ------------------------------------------------------------------
    # Incremental update detection (Cycles-style)
    # ------------------------------------------------------------------

    def view_update(self, context, depsgraph):
        """Called by Blender on scene changes.
        - New/deleted objects → handled incrementally in transform sync
        - Geometry MODIFIED on existing object → full reload (BLAS rebuild)
        - Material/NodeTree changed → fast material re-upload
        """
        global _ignis_full_dirty, _ignis_materials_dirty, _ignis_objects_dirty, _ignis_changed_objects
        global _ignis_deformed_meshes

        if _load_stage != LOAD_IDLE:
            return
        if not _ignis_initialized:
            return

        global _lighting_dirty
        has_material_change = False
        deformed_mesh_names = set()
        # Blender reports embedded shader trees with their owners. Names are
        # not unique: materials and worlds may both use "Shader Nodetree".
        for update in depsgraph.updates:
            uid = update.id
            if isinstance(uid, bpy.types.Object):
                _note_object(update)
            elif isinstance(uid, (bpy.types.Light, bpy.types.World)):
                _lighting_dirty = True
            elif isinstance(uid, bpy.types.Material):
                has_material_change = True
            elif isinstance(uid, bpy.types.Image):
                # Repaint or file reload can leave every metadata field unchanged.
                global _ignis_texture_bindings
                image_id = scene_export.image_identity(uid)
                if _ignis_texture_bindings and any(key[0] == image_id for key in _ignis_texture_bindings):
                    _ignis_texture_bindings = None
                    has_material_change = True
            elif isinstance(uid, bpy.types.NodeTree):
                # Embedded light/world trees must not trigger material export.
                if not uid.is_embedded_data:
                    has_material_change = True
                    _lighting_dirty = True
            elif isinstance(uid, bpy.types.Mesh):
                if update.is_updated_geometry:
                    deformed_mesh_names.add(uid.name)
            elif isinstance(uid, (bpy.types.Scene, bpy.types.Collection)):
                _ignis_objects_dirty = True
                _lighting_dirty = True

        if has_material_change:
            _ignis_materials_dirty = True

        # Geometry deformation → BLAS refit (fast) or full reload (topology change)
        if deformed_mesh_names:
            for mesh_name in deformed_mesh_names:
                # Use pre-built mapping from LOAD_TLAS
                obj_keys = _ignis_mesh_to_objkeys.get(mesh_name)
                if obj_keys:
                    for ok in obj_keys:
                        if ok in _ignis_blas_handles:
                            _ignis_deformed_meshes.add(ok)
                else:
                    # Also try direct match (obj_name == mesh_name)
                    if mesh_name in _ignis_blas_handles:
                        _ignis_deformed_meshes.add(mesh_name)
                    elif mesh_name in _ignis_known_objects:
                        _ignis_full_dirty = True

    # ------------------------------------------------------------------
    # Materials-only re-upload (fast)
    # ------------------------------------------------------------------

    def _update_materials(self, depsgraph):
        """Upload only parameters and shader code if all GPU indices are still valid."""
        global _ignis_frame_index
        materials_data, mat_map, textures = scene_export.export_materials(
            depsgraph, hidden_objects=_ignis_hidden_objects,
            existing_mapping=_ignis_mat_name_to_index)

        # The DLL only appends textures. A different binding order, image or
        # baked ramp requires fresh descriptors, including the trailing HDRI.
        # A changed material map also requires new per-triangle material IDs.
        if (mat_map != _ignis_mat_name_to_index or
                scene_export.texture_bindings(textures) != _ignis_texture_bindings):
            return False

        dll_wrapper.upload_materials(materials_data, max(len(mat_map), 1))
        _ignis_frame_index = 0
        dll_wrapper.set_int("reset_history", 1)
        return True

    # ------------------------------------------------------------------
    # Incremental mesh upload (Cycles-style live editing)
    # ------------------------------------------------------------------

    def _upload_new_objects(self, depsgraph, new_objects):
        """Upload new objects incrementally (Cycles-style live editing).

        new_objects: dict of object key to original object for newly added meshes.
        """
        global _ignis_blas_handles, _ignis_obj_to_mesh, _ignis_materials_dirty, _ignis_frame_index
        import numpy as np

        t0 = time.perf_counter()

        # Export only the new objects (not the full scene — avoids 10s hang on large scenes)
        unique_meshes = {}
        instances = []
        obj_to_mesh = {}
        for obj_name, obj in new_objects.items():
            mesh_key = obj_name
            obj_to_mesh[obj_name] = mesh_key
            if mesh_key in unique_meshes:
                continue
            eval_obj = None
            try:
                eval_obj = obj.evaluated_get(depsgraph)
                mesh = eval_obj.to_mesh()
                if mesh is None:
                    continue
                mesh.calc_loop_triangles()
                if len(mesh.loop_triangles) == 0:
                    continue
                tri_count = len(mesh.loop_triangles)
                raw_vert_count = tri_count * 3
                tri_loops = np.empty(raw_vert_count, dtype=np.int32)
                mesh.loop_triangles.foreach_get("loops", tri_loops)
                tri_verts_idx = np.empty(raw_vert_count, dtype=np.int32)
                mesh.loop_triangles.foreach_get("vertices", tri_verts_idx)
                all_pos = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
                mesh.vertices.foreach_get("co", all_pos)
                all_pos = all_pos.reshape(-1, 3)
                all_nrm = np.empty(len(mesh.loops) * 3, dtype=np.float32)
                try:
                    mesh.corner_normals.foreach_get("vector", all_nrm)
                except (AttributeError, RuntimeError):
                    mesh.calc_normals_split()
                    mesh.loops.foreach_get("normal", all_nrm)
                all_nrm = all_nrm.reshape(-1, 3)
                positions = all_pos[tri_verts_idx]
                normals = all_nrm[tri_loops]
                uvs = np.zeros((raw_vert_count, 2), dtype=np.float32)
                if mesh.uv_layers.active is not None:
                    all_uvs = np.empty(len(mesh.uv_layers.active.data) * 2, dtype=np.float32)
                    mesh.uv_layers.active.data.foreach_get("uv", all_uvs)
                    uvs = all_uvs.reshape(-1, 2)[tri_loops]
                tri_mat_indices = np.empty(tri_count, dtype=np.int32)
                mesh.loop_triangles.foreach_get("material_index", tri_mat_indices)
                indices = np.arange(raw_vert_count, dtype=np.uint32)
                unique_meshes[mesh_key] = {
                    "positions": np.ascontiguousarray(positions.flatten(), dtype=np.float32),
                    "normals": np.ascontiguousarray(normals.flatten(), dtype=np.float32),
                    "uvs": np.ascontiguousarray(uvs.flatten(), dtype=np.float32),
                    "indices": indices,
                    "vertex_count": raw_vert_count,
                    "index_count": raw_vert_count,
                    "tri_count": tri_count,
                    "tri_material_indices": tri_mat_indices,
                }
                instances.append({
                    "mesh_key": mesh_key,
                    "material_slots": [s.material for s in obj.material_slots],
                })
            except Exception:
                _log_exception(f"incremental export '{obj_name}'")
            finally:
                if eval_obj is not None:
                    eval_obj.to_mesh_clear()

        uploaded = 0
        for obj_name in new_objects:
            mesh_key = obj_to_mesh.get(obj_name)
            if not mesh_key:
                continue

            # Register the obj→mesh mapping
            _ignis_obj_to_mesh[obj_name] = mesh_key

            # If this mesh_key already has a BLAS (shared mesh data), skip upload
            if mesh_key in _ignis_blas_handles:
                continue

            if mesh_key not in unique_meshes:
                continue
            mdata = unique_meshes[mesh_key]

            # Upload mesh geometry → BLAS
            positions = np.ascontiguousarray(mdata["positions"], dtype=np.float32)
            indices = np.ascontiguousarray(mdata["indices"], dtype=np.uint32)
            blas_handle = dll_wrapper.upload_mesh(positions, mdata["vertex_count"],
                                                   indices, mdata["index_count"])
            if blas_handle < 0:
                _log(f"  BLAS upload failed for '{mesh_key}'")
                continue

            # Upload attributes (normals + UVs + vertex colors)
            normals = np.ascontiguousarray(mdata["normals"], dtype=np.float32)
            uvs = np.ascontiguousarray(mdata["uvs"], dtype=np.float32)
            vcols = mdata.get("vcols")
            if vcols is not None:
                vcols = np.ascontiguousarray(vcols, dtype=np.float32)
            dll_wrapper.upload_mesh_attributes(blas_handle, normals, uvs, mdata["vertex_count"], vcols)

            # Upload per-primitive material IDs
            for inst_data in instances:
                if inst_data["mesh_key"] == mesh_key:
                    slots = inst_data.get("material_slots", [])
                    n_slots = max(len(slots), 1)
                    default_idx = _ignis_mat_name_to_index.get('__ignis_default__', 0)
                    slot_to_global = [default_idx] * n_slots
                    for i, mat in enumerate(slots):
                        if mat and mat.name in _ignis_mat_name_to_index:
                            slot_to_global[i] = _ignis_mat_name_to_index[mat.name]
                    tri_mat = mdata.get("tri_material_indices")
                    if tri_mat is not None:
                        clamped = np.clip(tri_mat, 0, n_slots - 1)
                        global_ids = np.asarray(slot_to_global, dtype=np.uint32)[clamped]
                        dll_wrapper.upload_mesh_primitive_materials(
                            blas_handle, global_ids, mdata["tri_count"])
                    break

            _ignis_blas_handles[mesh_key] = blas_handle
            _ignis_mesh_signatures.pop(mesh_key, None)
            obj_ref = bpy.data.objects.get(mesh_key)
            if obj_ref and obj_ref.data:
                _ignis_mesh_to_objkeys.setdefault(obj_ref.data.name, []).append(mesh_key)
            uploaded += 1
            _log(f"  Incremental BLAS: '{mesh_key}' ({mdata['tri_count']} tris) -> handle {blas_handle}")

        # Register all new objects as known
        for obj_name in new_objects:
            _ignis_known_objects.add(obj_name)

        # New materials might be needed
        if uploaded > 0:
            _ignis_materials_dirty = True
            _ignis_frame_index = 0

        dt = time.perf_counter() - t0
        _log(f"  Incremental upload: {uploaded} new, {len(new_objects) - uploaded} shared -- {dt:.3f}s")

    # ------------------------------------------------------------------
    # RenderEngine callbacks
    # ------------------------------------------------------------------

    def view_draw(self, context, depsgraph):
        """Called on every viewport redraw."""
        global _ignis_frame_index, _ignis_full_dirty, _ignis_materials_dirty
        global _load_stage, _ignis_instance_count, _load_start_time
        global _ignis_last_draw_time, _lighting_dirty, _restart_requested
        global _ignis_byte_buffer, _ignis_gpu_texture
        global _load_error

        region = context.region
        w, h = region.width, region.height
        self._last_w, self._last_h = w, h

        if w < 32 or h < 32:
            return
        if _load_error:
            loading_screen.draw(w, h, _load_error, 0.0)
            return
        now = time.perf_counter()
        if _ignis_initialized and _load_stage == LOAD_IDLE:
            if _restart_requested:
                _ignis_shutdown()
            elif _last_scene != context.scene.session_uid:
                _ignis_full_dirty = True
            elif now - _ignis_last_draw_time > 3.0:
                _ignis_frame_index = 0
                _lighting_dirty = True
                dll_wrapper.set_int("reset_history", 1)
        if _load_stage == LOAD_IDLE:
            _restart_requested = False
        _ignis_last_draw_time = now

        # ── First contact: capture viewport and start cross-fade ──
        if not _ignis_initialized and _load_stage == LOAD_IDLE:
            _load_stage = LOAD_FADEIN
            _load_start_time = time.perf_counter()
            loading_screen.reset()
            loading_screen.draw(w, h, "", 0.0)
            self.tag_redraw()
            return

        # ── Loading screen: show and process one stage per call ──
        if _load_stage != LOAD_IDLE:
            loading_screen.draw(w, h, _load_status, _load_progress)
            try:
                done = self._tick_staged_load(depsgraph)
            except Exception:
                _log_exception("view_draw -> _tick_staged_load")
                _load_stage = LOAD_IDLE
                done = True
            if done and _load_progress < 1.0:
                _load_error = "Load failed. Check ignis-rt.log and use Reload Scene."
                _ignis_full_dirty = True
            self.tag_redraw()
            return

        if _ignis_full_dirty:
            self._begin_staged_load(depsgraph)
            loading_screen.draw(w, h, "Preparing scene...", 0.0)
            self.tag_redraw()
            return

        # Snapshot changes before the incremental paths consume their flags.
        editing = _ignis_materials_dirty
        if _ignis_materials_dirty:
            _ignis_materials_dirty = False
            try:
                if not self._update_materials(depsgraph):
                    _log("Material IDs or texture bindings changed, rebuilding scene")
                    self._begin_staged_load(depsgraph)
                    self.tag_redraw()
                    return
            except Exception:
                _log_exception("material live update")
        lighting_changed = _sync_lighting(depsgraph)

        # ── Deformation + Transform sync globals ──
        global _ignis_deformed_meshes
        global _ignis_obj_to_mesh, _ignis_objects_dirty
        global _ignis_changed_objects, _ignis_cached_tlas, _ignis_objkey_to_tlas
        global _ignis_instance_count, _ignis_parent_groups, _ignis_direct_objects

        # ── Deformation sync ──
        if _ignis_deformed_meshes and _ignis_blas_handles:
            editing = True
            from .deformation import sync_mesh
            deformed = _ignis_deformed_meshes
            _ignis_deformed_meshes = set()
            for obj_key in deformed:
                blas_idx = _ignis_blas_handles.get(obj_key)
                if blas_idx is None:
                    continue
                try:
                    obj_ref = bpy.data.objects.get(obj_key)
                    if obj_ref is None:
                        continue
                    previous = _ignis_mesh_signatures.get(obj_key)
                    signature = sync_mesh(depsgraph.id_eval_get(obj_ref), blas_idx,
                                          dll_wrapper, _ignis_mat_name_to_index, previous)
                    if signature != previous:
                        _ignis_mesh_signatures[obj_key] = signature
                        # All updated BLAS addresses go into a single TLAS rebuild.
                        _ignis_objects_dirty = True
                except Exception:
                    # A failed native rebuild can invalidate the previous BLAS.
                    # Never trace a frame with those stale device addresses.
                    _log_exception(f"deformation refit '{obj_key}'")
                    self._begin_staged_load(depsgraph)
                    self.tag_redraw()
                    return

        # ── Transform sync ──
        _need_full_sync = _ignis_objects_dirty
        _changed = _ignis_changed_objects
        editing |= bool(_need_full_sync or _changed)
        _ignis_objects_dirty = False
        _ignis_changed_objects = set()
        global _ignis_frames_since_sync

        # No periodic forced sync — rely on depsgraph/undo handlers to flag changes.
        # The old periodic sync iterated all objects every N frames causing stutters.

        if _changed and not (_ignis_parent_groups or _ignis_direct_objects):
            _need_full_sync = True
        if _ignis_blas_handles is not None and (_need_full_sync or _changed):
            _ignis_frames_since_sync = 0

            # ── Fast path: hierarchy-based transform update (no depsgraph iteration) ──
            if not _need_full_sync and _changed and (_ignis_parent_groups or _ignis_direct_objects):
                all_indices = []
                all_transforms = []
                try:
                    for obj_name in _changed:
                        if obj_name in _ignis_parent_groups:
                            group = _ignis_parent_groups[obj_name]
                            obj_ref = bpy.data.objects.get(obj_name)
                            if obj_ref is None:
                                _need_full_sync = True
                                break
                            obj_eval = depsgraph.id_eval_get(obj_ref)
                            parent_vk = scene_export.COORD_CONV @ np.array(obj_eval.matrix_world, dtype=np.float32)
                            children_vk = parent_vk @ group["relative"]
                            children_3x4 = children_vk[:, :3, :].reshape(-1, 12)
                            all_indices.extend(group["indices"].tolist())
                            all_transforms.append(children_3x4)
                        elif obj_name in _ignis_direct_objects:
                            idx = _ignis_direct_objects[obj_name]
                            obj_ref = bpy.data.objects.get(obj_name)
                            if obj_ref is None:
                                _need_full_sync = True
                                break
                            obj_eval = depsgraph.id_eval_get(obj_ref)
                            xform = scene_export._matrix_to_3x4_row_major(obj_eval.matrix_world)
                            all_indices.append(idx)
                            all_transforms.append(np.array([xform], dtype=np.float32))
                        else:
                            # Unknown object (new duplicate, pasted, etc.) → full sync
                            _need_full_sync = True
                            break

                    if not _need_full_sync and all_indices:
                        idx_arr = np.array(all_indices, dtype=np.uint32)
                        xfm_arr = np.concatenate(all_transforms, axis=0).flatten().astype(np.float32)
                        if not dll_wrapper.update_instance_transforms(idx_arr, xfm_arr, len(all_indices)):
                            _need_full_sync = True
                        # No frame_index reset — DLSS RR handles motion via motion vectors
                except Exception:
                    _log_exception("hierarchy transform sync")
                    _need_full_sync = True

            # ── Full sync: iterate depsgraph (undo, add/remove, fallback) ──
            if _need_full_sync:
                cur_instances = []
                new_objects = {}
                _sync_obj_count = 0
                # Collect parent hierarchy info during iteration
                _parent_children_sync = {}  # parent_name → [(tlas_idx, parent_vk_4x4, child_vk_4x4)]
                for inst in depsgraph.object_instances:
                    obj = inst.object
                    if obj.type != 'MESH':
                        continue
                    if not inst.show_self:
                        continue
                    if obj.name in _ignis_hidden_objects and not inst.is_instance:
                        continue
                    if obj.hide_viewport:
                        continue
                    try:
                        if obj.hide_get():
                            continue
                    except RuntimeError:
                        pass
                    if hasattr(obj, 'visible_camera') and not obj.visible_camera:
                        continue
                    _sync_obj_count += 1
                    if obj.library:
                        obj_key = f"{obj.library.filepath}:{obj.name}"
                    else:
                        obj_key = obj.name
                    mesh_key = _ignis_obj_to_mesh.get(obj_key)
                    if mesh_key is None:
                        mesh_key = obj_key
                    if mesh_key and mesh_key in _ignis_blas_handles:
                        xform = scene_export._matrix_to_3x4_row_major(inst.matrix_world)
                        tlas_idx = len(cur_instances)
                        cur_instances.append((mesh_key, obj_key, xform))
                        # Detect collection instance hierarchy for fast path
                        if inst.is_instance and inst.parent:
                            pname = inst.parent.name
                            parent_vk = scene_export.COORD_CONV @ np.array(inst.parent.matrix_world, dtype=np.float32)
                            child_vk = scene_export.COORD_CONV @ np.array(inst.matrix_world, dtype=np.float32)
                            _parent_children_sync.setdefault(pname, []).append((tlas_idx, parent_vk, child_vk))
                    else:
                        if obj_key not in _ignis_known_objects and obj_key not in new_objects:
                            new_objects[obj_key] = obj.original

                if new_objects:
                    try:
                        self._upload_new_objects(depsgraph, new_objects)
                    except Exception:
                        _log_exception("incremental mesh upload")
                        for obj_name in new_objects:
                            _ignis_known_objects.add(obj_name)
                    cur_instances = []
                    _parent_children_sync = {}
                    for inst in depsgraph.object_instances:
                        obj = inst.object
                        if obj.type != 'MESH' or not inst.show_self or obj.hide_viewport:
                            continue
                        if not inst.is_instance and (obj.name in _ignis_hidden_objects or obj.hide_get()):
                            continue
                        if not getattr(obj, 'visible_camera', True):
                            continue
                        obj_key = f"{obj.library.filepath}:{obj.name}" if obj.library else obj.name
                        mesh_key = _ignis_obj_to_mesh.get(obj_key)
                        if mesh_key and mesh_key in _ignis_blas_handles:
                            xform = scene_export._matrix_to_3x4_row_major(inst.matrix_world)
                            tlas_idx = len(cur_instances)
                            cur_instances.append((mesh_key, obj_key, xform))
                            if inst.is_instance and inst.parent:
                                pname = inst.parent.name
                                parent_vk = scene_export.COORD_CONV @ np.array(inst.parent.matrix_world, dtype=np.float32)
                                child_vk = scene_export.COORD_CONV @ np.array(inst.matrix_world, dtype=np.float32)
                                _parent_children_sync.setdefault(pname, []).append((tlas_idx, parent_vk, child_vk))

                for hair_key, blas_idx in _ignis_blas_handles.items():
                    if '__hair_' in hair_key:
                        parent_name = hair_key.split('__hair_')[0]
                        for mk, ok, xf in cur_instances:
                            if mk == parent_name:
                                cur_instances.append((hair_key, ok, xf))
                                break

                _ignis_cached_tlas = list(cur_instances)
                _ignis_objkey_to_tlas = {}
                for i, (_, ok, _) in enumerate(_ignis_cached_tlas):
                    _ignis_objkey_to_tlas.setdefault(ok, []).append(i)

                # Rebuild hierarchy caches from depsgraph data
                _ignis_parent_groups = {}
                for pname, children in _parent_children_sync.items():
                    indices = np.array([c[0] for c in children], dtype=np.uint32)
                    # Compute relative in Vulkan space: inv(parent_vk) @ child_vk
                    parent_vk = children[0][1]  # all share same parent
                    parent_inv = np.linalg.inv(parent_vk)
                    relatives = np.array([parent_inv @ c[2] for c in children], dtype=np.float32)
                    _ignis_parent_groups[pname] = {"indices": indices, "relative": relatives}

                _ignis_direct_objects = {}
                for ok, indices in _ignis_objkey_to_tlas.items():
                    if len(indices) == 1 and ok not in _ignis_parent_groups:
                        _ignis_direct_objects[ok] = indices[0]

                count = len(cur_instances)
                if count > 0:
                    InstanceArray = TLASInstance * count
                    tlas_arr = InstanceArray()
                    for i, (mesh_key, _, xform) in enumerate(cur_instances):
                        blas_idx = _ignis_blas_handles[mesh_key]
                        tlas_arr[i].blasIndex = blas_idx
                        for j in range(12):
                            tlas_arr[i].transform[j] = xform[j]
                        tlas_arr[i].customIndex = blas_idx
                        tlas_arr[i].mask = 0xFF
                    if not dll_wrapper.build_tlas(tlas_arr, count):
                        _log("Failed to refresh acceleration structure, reloading scene")
                        self._begin_staged_load(depsgraph)
                        self.tag_redraw()
                        return
                    if count != _ignis_instance_count or new_objects:
                        _ignis_frame_index = 0
                        dll_wrapper.set_int("reset_history", 1)
                    _ignis_instance_count = count
                else:
                    _ignis_instance_count = 0

                if _ignis_frame_index < 2:
                    _log(f"  sync: {_sync_obj_count} mesh objects, {len(cur_instances)} known, {len(new_objects)} new")

        # Do not keep displaying the last object's stale acceleration structure.
        if not _ignis_instance_count:
            gpu.state.active_framebuffer_get().clear(color=(0.04, 0.04, 0.04, 1.0))
            return

        # Measure Blender overhead (time between view_draw calls)
        from . import perf_overlay as _prf
        _prf.end("blender")    # end of gap since last view_draw
        _prf.begin("blender")  # start measuring gap for next frame

        # CPU profiling
        from . import perf_overlay as _prf
        _prf.begin("sync")

        # Sync scene properties
        props = context.scene.ignis_rt
        dll_wrapper.set_int("hybrid_rasterization", 1 if props.hybrid_rasterization else 0)
        dll_wrapper.set_int("backface_culling", 1 if props.backface_culling else 0)
        dll_wrapper.set_int("restir_di", 1 if props.restir_di else 0)
        dll_wrapper.set_int("debug_view", int(props.debug_view))
        dll_wrapper.set_int("surface_gi", int(props.surface_gi))
        dll_wrapper.set_float("surface_gi_size", props.surface_gi_size)
        dll_wrapper.set_int("indirect_only", int(props.indirect_only))
        # Auto sky colors always on — sun/ambient come from World settings
        dll_wrapper.set_int("auto_sky_colors", 1)
        # Sync World background color (from Surface → Background node)
        world_rgb = None
        try:
            world = context.scene.world
            if world and world.node_tree:
                for wnode in world.node_tree.nodes:
                    if wnode.type == 'BACKGROUND':
                        wc = wnode.inputs.get('Color')
                        ws = wnode.inputs.get('Strength')
                        if wc and ws:
                            s = float(ws.default_value)
                            world_rgb = tuple(float(c) * s for c in wc.default_value[:3])
                            dll_wrapper.set_float("world_bg_r", float(wc.default_value[0]) * s)
                            dll_wrapper.set_float("world_bg_g", float(wc.default_value[1]) * s)
                            dll_wrapper.set_float("world_bg_b", float(wc.default_value[2]) * s)
                        break
        except Exception:
            pass

        # Keep the DLSS/DLAA tonemap path aligned with Blender's active Color Management.
        _vs = context.scene.view_settings
        # Match Blender viewport color management exactly:
        # Blender exposes user-controlled view exposure/gamma in Color Management, not an
        # extra renderer-side auto exposure stage.
        # Blender references:
        # - source/blender/editors/interface/templates/interface_template_color_management.cc
        #   `template_colormanaged_view_settings()`
        # - source/blender/imbuf/intern/colormanagement.cc
        #   `get_display_buffer_processor()`
        dll_wrapper.set_int("auto_exposure", 0)
        if _ignis_disable_tonemap_test:
            # Perf isolation path:
            # bypass Blender LUT/OCIO tonemap and use a minimal SDR transfer only.
            # This keeps the image visible while removing the runtime LUT path as a suspect.
            dll_wrapper.set_float("exposure", 1.0)
            dll_wrapper.set_int("tonemap_mode", 7)
            dll_wrapper.set_float("saturation", 1.0)
            dll_wrapper.set_float("contrast", 0.0)
            if _ignis_frame_index < 3:
                _log("Color path: TONEMAP BYPASS TEST (mode 7, LUT disabled)")
        else:
            _lut_ok = False
            try:
                _lut_ok = _bake_view_transform_lut(context.scene)
            except Exception as _e:
                _log(f"Runtime LUT rebake failed: {_e}")

            _display_name = context.scene.display_settings.display_device
            _use_exact_standard_srgb = (
                _display_name == "sRGB"
                and _vs.view_transform == "Standard"
                and getattr(_vs, "look", "") in ("", "None")
                and abs(float(getattr(_vs, "gamma", 1.0)) - 1.0) <= 1e-6
                and not bool(getattr(_vs, "use_white_balance", False))
                and not bool(getattr(_vs, "use_curve_mapping", False))
            )

            if _use_exact_standard_srgb:
            # Exact Standard+sRGB fast path.
            # Blender reference:
            # - source/blender/imbuf/opencolorio/intern/libocio/libocio_display_processor.cc
            #   `create_ocio_display_processor()`
            # For Standard on the sRGB display with neutral look/gamma/white-balance/curves,
            # the correct SDR path is scene-linear exposure followed by the sRGB transfer
            # function, without the log-domain runtime LUT indirection.
                dll_wrapper.set_float("exposure", 2.0 ** _vs.exposure)
                dll_wrapper.set_int("tonemap_mode", 7)
                # Keep Blender-exact behavior when saturation stays at 1.0, but allow the
                # Ignis saturation slider as an optional post-display tweak.
                dll_wrapper.set_float("saturation", props.saturation)
                dll_wrapper.set_float("contrast", 0.0)
                if _ignis_frame_index < 3:
                    _log("Color path: Standard+sRGB exact (mode 7)")
            elif _lut_ok:
            # Exact Blender color management path:
            # Blender's display processor already contains the full display/view/look/gamma chain.
            # We still allow Ignis saturation as an optional post-display tweak; exact Blender
            # matching remains the neutral default at saturation=1.0.
            # Blender reference:
            # - source/blender/imbuf/opencolorio/intern/libocio/libocio_display_processor.cc
            #   create_ocio_display_processor()
                dll_wrapper.set_float("exposure", 1.0)
                dll_wrapper.set_int("tonemap_mode", 5)
                dll_wrapper.set_float("saturation", props.saturation)
                dll_wrapper.set_float("contrast", 0.0)
                if _ignis_frame_index < 3:
                    _log("Color path: Runtime Blender LUT (mode 5)")
            else:
                _blender_exposure = 2.0 ** _vs.exposure
                _vt = _vs.view_transform
                _tonemap_mode = 6 if _vt == 'Raw' else 0
                _look = _vs.look
                _look_contrast = 0.0
                if 'High Contrast' in _look: _look_contrast = 0.4
                elif 'Medium High' in _look: _look_contrast = 0.3
                elif 'Medium Contrast' in _look: _look_contrast = 0.2
                elif 'Medium Low' in _look: _look_contrast = 0.1
                elif 'Low Contrast' in _look: _look_contrast = 0.0
                elif 'Very High' in _look: _look_contrast = 0.5
                dll_wrapper.set_float("exposure", _blender_exposure)
                dll_wrapper.set_int("tonemap_mode", _tonemap_mode)
                dll_wrapper.set_float("contrast", _look_contrast)
                dll_wrapper.set_float("saturation", props.saturation)
                if _ignis_frame_index < 3:
                    _log(f"Color path: fallback tonemap mode {_tonemap_mode}")

        _prf.end("sync")

        # Camera
        _prf.begin("render")
        try:
            cam = scene_export.export_camera(context)

            navigating = getattr(context.region_data, "is_navigating", False)
            playing = bool(context.screen and context.screen.is_animation_playing)
            moving, cut = _motion.update(
                now, cam, context.scene.frame_current_final,
                navigating or playing, editing or lighting_changed, props.settle_delay)
            reset_gi, relight, history = _motion.relight(
                now, props, world_rgb, lighting_changed, editing, _last_lights, _last_sun)
            dll_wrapper.set_int("surface_gi_history", history)
            if props.surface_gi and reset_gi:
                dll_wrapper.set_int("surface_gi_reset", 1)
            if cut or relight:
                dll_wrapper.set_int("reset_history", 1)
                _ignis_frame_index = 0
            spp, bounces = realtime.sampling(props, moving)
            display_signature = (
                spp, bounces, props.restir_di, props.saturation, props.surface_gi_history,
                _vs.exposure, _vs.gamma, _vs.view_transform, _vs.look, _ignis_cm_lut_signature,
                *(cam.get(key) for key in ("dof_aperture", "dof_focus_dist", "dof_blades",
                                          "dof_rotation", "dof_ratio")),
            )
            still = _motion.accumulate(
                props.stabilize_reflections and props.debug_view == '0',
                cut or reset_gi or _ignis_frame_index == 0,
                display_signature, moving)
            dll_wrapper.set_int("moving_history", int(moving))
            dll_wrapper.set_int("still_frames", still)
            dll_wrapper.set_int("spp", spp)
            dll_wrapper.set_int("max_bounces", bounces)

            # DOF settings
            dll_wrapper.set_float("dof_aperture", cam.get("dof_aperture", 0.0))
            dll_wrapper.set_float("dof_focus_dist", cam.get("dof_focus_dist", 10.0))
            dll_wrapper.set_int("dof_blades", cam.get("dof_blades", 0))
            dll_wrapper.set_float("dof_rotation", cam.get("dof_rotation", 0.0))
            dll_wrapper.set_float("dof_ratio", cam.get("dof_ratio", 1.0))

            dll_wrapper.set_camera(
                cam["view_inv"], cam["proj_inv"],
                cam["view"], cam["proj"],
                _ignis_frame_index,
            )

            # Render
            _prf.end("render")
            _prf.begin("gpu")
            global _ignis_rendering
            _ignis_rendering = True
            try:
                dll_wrapper.render_frame()
            except Exception as _render_err:
                _log(f"render_frame error: {_render_err}")
                _ignis_rendering = False
                return
            _prf.end("gpu")

            # Display
            _prf.begin("interop")
            try:
                # Vulkan Blender has no active WGL context. Use the same
                # path tracer and present via Blender's GPU API instead.
                gl_ok = gpu.platform.backend_type_get() == 'OPENGL' and dll_wrapper.draw_gl(w, h)
            except Exception as _gl_err:
                _log(f"draw_gl error: {_gl_err}")
                _ignis_rendering = False
                return
            _ignis_rendering = False
            if not gl_ok:
                # GPUTexture requires a FLOAT buffer. Transfer four bytes,
                # not four floats, per pixel. Set the unused alpha byte to
                # 0x3f so every RGB bit pattern represents a finite float.
                rw = dll_wrapper.get_int("render_width") or w
                rh = dll_wrapper.get_int("render_height") or h
                pixel_count = rw * rh
                if _ignis_byte_buffer is None or len(_ignis_byte_buffer) != pixel_count:
                    _ignis_byte_buffer = np.empty((pixel_count, 4), dtype=np.uint8)
                # The native copy packs the 0x3f exponent directly into
                # alpha, avoiding an extra strided pass over the entire frame.
                dll_wrapper.set_int("packed_readback", 1)
                try:
                    ok = dll_wrapper.readback(_ignis_byte_buffer.ctypes.data, _ignis_byte_buffer.nbytes)
                finally:
                    dll_wrapper.set_int("packed_readback", 0)
                if ok:
                    pixels = _ignis_byte_buffer.view(np.float32).ravel()
                    gpu_buf = gpu.types.Buffer('FLOAT', pixel_count, pixels)
                    _ignis_gpu_texture = gpu.types.GPUTexture((rw, rh), format='R32F', data=gpu_buf)
                    _draw_texture_flipped(_ignis_gpu_texture, w, h)
                    if _ignis_frame_index < 3:
                        _log(f"Blender GPU presentation OK ({rw}x{rh} -> {w}x{h})")
                elif _ignis_gpu_texture is not None:
                    _draw_texture_flipped(_ignis_gpu_texture, w, h)

            _prf.end("interop")
            _ignis_frame_index += 1
        except Exception:
            _log_exception(f"view_draw render/display (frame {_ignis_frame_index})")

        # Loading screen fade-out overlay (cross-fade from loader to render)
        if loading_screen.draw_fadeout(w, h):
            pass  # still fading — will redraw

        # FPS overlay
        _fps_mode = props.fps_overlay
        _fps_pos = props.fps_position
        if _fps_mode != 'OFF':
            from . import perf_overlay
            perf_overlay.update()
            perf_overlay.draw_fps(w, h, _fps_mode, _fps_pos)

        # GPU profiler overlay
        if props.show_gpu_profiler:
            from . import perf_overlay
            perf_overlay.draw_gpu_profiler(w, h, _fps_mode != 'OFF', _fps_mode, _fps_pos)

        # Keep refining the image without sleeping on Blender's UI thread.
        _request_frame(self, context, props, now)

    # Final render (F12)
    def update(self, data, depsgraph):
        pass

    def render(self, depsgraph):
        self.report({'ERROR'}, "Ignis RT is a viewport engine. Use Cycles or EEVEE for F12.")
