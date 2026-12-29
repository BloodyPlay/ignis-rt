<p align="center">
  <img src="icons/ignis_logo.png" width="280" alt="Ignis RT">
</p>

# Ignis RT Real-Time 0.4.0

This Blender viewport fork builds on [Ignis RT 0.2.1 by kalexis1994](https://github.com/kalexis1994/ignis-rt/tree/0.2.1). It uses Vulkan ray tracing and NVIDIA DLSS Ray Reconstruction. You can navigate, move objects and edit the lighting directly in the 3D Viewport.

**Быстрый запуск**

В окне 3D-вида нажмите **F3** и выберите **Ignis RT 60 FPS** для быстрого просмотра или **Ignis RT Real-Time** для запуска с текущими настройками сцены. Чтобы вернуться к ручным настройкам качества, отключите **Target 60 FPS**. При первом запуске дождитесь компиляции шейдера. Параметры качества находятся в **Render Properties → Real-Time Viewport**. Для финального рендера F12 переключитесь на Cycles или EEVEE.

В **Render Properties → Global Illumination** включён динамический непрямой свет. Параметр **Indirect Only** показывает отражения и свет, который пришёл после первого попадания луча в поверхность. Для проверки подвигайте лампу рядом с цветной стеной и посмотрите, как меняется оттенок тени на полу.

## Frame rate and reflections

- **F3 → Ignis RT 60 FPS** enables **Target 60 FPS** for this scene. The profile uses DLSS Performance, a maximum output edge of 896 pixels, one sample per pixel and two base bounces. It preserves the saved manual settings and the current GI switch. These settings also apply while stationary.
- The display fills the viewport. For example, a 1270 × 815 region uses a 448 × 287 tracing grid, a reconstructed 896 × 574 image and a final scale to fit. Fine detail can look softer. Actual frame rate depends on geometry, lighting, GPU load and Blender's playback timing.
- **Stabilize Reflections** is on by default. Ray Reconstruction receives material albedos, roughness, normals and specular hit distance. After reconstruction the renderer uses motion vectors to sample the previous image during navigation. While stationary, the history weight increases over 48 frames. Large local differences reduce the weight. Turn this option off to compare frames or diagnose ghosting.

## Dynamic global illumination

In **Final** view, primary diffuse rays and glossy reflections trace against the scene. The renderer reuses incident diffuse radiance in a sparse world-space grid keyed by position, orientation, material and instance. It stores indirect contributions after evaluating emission and direct light at each hit. On a two-bounce cache miss, or a staggered refresh, an extra cosine ray seeds the secondary surface. A ray hitting a smooth metal in a reflection can take one additional reflection segment. The cache uses 40 MiB of GPU memory. The old SHARC buffers are no longer allocated for this path.

- **Dynamic Global Illumination** switches the cache and additional tracing on or off. With it disabled the ordinary path tracer still computes indirect light up to the configured depth.
- **Surface Cell Size** defaults to 0.12 Blender units at close range. Try 0.04–0.08 for small details or thin interior walls. Cells grow in powers of two at long range.
- **History Frames** limits smoothing in the compute resolve. Slow local light changes use at most two frames of smoothing. Abrupt light changes reset both diffuse and denoiser history. Geometry and material edits invalidate the surface cache.
- **Indirect Only** hides the sky and direct lighting from the first surface while preserving secondary paths and DLSS reconstruction. Use Final view to access this mode.

Before reading or updating a cell, the shader traces a short segment to a shared point above the cell. An obstruction blocks reuse and the renderer traces the indirect path locally. This prevents a continuous floor from sharing cached light across a partition in the wall test below.

This independent Vulkan implementation uses an approximate cache. Small gaps, intersecting geometry and fine contact detail can still produce artifacts. It does not import Unreal Engine or use Lumen's surface cards.

## What changed in this fork

- Both the Vulkan and OpenGL display backends in Blender are supported. OpenGL can share the rendered texture directly. Vulkan uses a cached host transfer and a small display shader.
- The renderer starts at the viewport size with a configurable longest edge. Small windows no longer render at a forced 1920-pixel width.
- With interactive sampling enabled and Target 60 FPS off, navigation, edits and playback use one sample and a two-bounce base budget. After 0.25 seconds at rest, the saved quality settings return. Ordinary camera movement preserves temporal history.
- Unchanged lights stay on the GPU. Editing a lamp no longer re-exports all materials. Material edits reuse the existing texture table when its bindings are unchanged.
- Mesh edits read the complete evaluated geometry. GPU resources and temporary meshes are released on reload.
- A validated Vulkan pipeline cache is stored next to the log. The first launch after a driver change can take longer.

<p align="center">
  <img src="docs/surface-gi.png" alt="Ignis RT viewport render">
</p>

![Vulkan](https://img.shields.io/badge/Vulkan-1.3-red) ![Platform](https://img.shields.io/badge/Platform-Windows-blue) ![Blender](https://img.shields.io/badge/Blender-5.0%2B-orange) ![GPU](https://img.shields.io/badge/GPU-NVIDIA%20RTX-green)

## Features

### Path Tracing
- **Hardware RT** with Vulkan ray query (RTX cores)
- **Configurable bounces** (2–8 in the add-on)
- **Multi-SPP** (1–10 samples per pixel per frame in the add-on)
- **GGX microfacet BRDF** (Cook-Torrance) with importance sampling
- **Cycles-style glass** (GGX refraction, Fresnel, rough glass)
- **Stochastic transparency** (Transparent BSDF passthrough, alpha cutout)
- **Multiple Importance Sampling** for emissive triangle NEE
- **Russian Roulette** with perceptual sqrt weighting

### Denoising & Upscaling
- **DLSS Ray Reconstruction** — neural denoiser that replaces traditional denoising + upscaling in one pass (all RTX GPUs)
- **NRD ReLAX + SIGMA** optional in custom native builds
- **DLSS Super Resolution** — temporal upscaling (Ultra Performance to DLAA)
- **Auto-exposure** with GPU histogram and EMA smoothing

### Blender Integration
- **Native viewport render engine** (no external windows)
- **Blender 5.0+** with extension system support
- **Staged loading** with animated loading screen
- **Per-frame sync** for transforms, lights, materials
- **Material support**: Principled BSDF, Diffuse, Glossy, Glass, Transparent, Emission, Mix Shader, Add Shader
- **Shader node evaluation**: ColorRamp, MixRGB, Math, Gamma, Invert, Bright/Contrast, Hue/Sat, Clamp, Map Range
- **Alpha cutout** from texture (fence, wireframe, leaf materials)
- **Bump-to-roughness** conversion for frosted glass at low SPP
- **Backface culling** toggle
- **Reload Scene** button for manual refresh

### Sky & Lighting
- **Procedural sky** with Preetham/Rayleigh+Mie atmospheric scattering
- **Dynamic diffuse GI** with world-space caching and real shadow rays
- **Sun + point/spot/area lights** with soft shadows
- **Emissive materials** with MIS light sampling

## Requirements

- **GPU**: NVIDIA RTX series (RTX 20/30/40/50 — hardware ray tracing required)
- **OS**: Windows 10/11
- **Blender**: 5.0+ (tested with Blender 5.3.1)
- **Build tools**: CMake 3.20+, Visual Studio 2022, Vulkan SDK 1.3+

## Install (Addon)

Use the ZIP built from this branch. It uses the same extension ID as upstream and replaces the original add-on.

1. Edit > Preferences > Add-ons > Install from Disk > select zip
2. Enable **Ignis RT Real-Time**.
3. In a 3D Viewport, press **F3** and run **Ignis RT Real-Time**, or use the **View** menu. The command selects **Ignis RT** as the scene engine and switches that viewport to Rendered shading.
4. Open **Render Properties → Performance → FPS Overlay** to measure frame rate. For heavy scenes, try **DLSS → Performance** with **Longest Edge → 1280 px**. Click **Apply Display Settings** to restart the renderer with those settings or refit it to a resized viewport.

The default DLSS preset is Balanced. Frame rate depends on GPU load, screen size, materials and scene complexity. For a live preview, use one rendered viewport at a time. Switch back to Cycles or EEVEE for F12.

## Building from Source

The Windows packaging path uses Python 3.11+, an x64 MSVC developer shell, CMake, Vulkan SDK and [NVIDIA DLSS v310.5.3](https://github.com/NVIDIA/DLSS/tree/v310.5.3). Place its headers under `vendor/ngx_sdk/include/ngx/` and `nvsdk_ngx_d.lib` under `vendor/ngx_sdk/lib/`. Get [the upstream ZIP](https://github.com/kalexis1994/ignis-rt/releases/download/0.2.1/ignis_rt_0.2.1.zip) for unchanged compiled shaders, icons and NVIDIA runtimes. Build the three viewport shaders from source with the same revision as the DLL.

```powershell
cmake -S . -B build -DIGNIS_USE_DLSS=ON -DIGNIS_USE_NRD=OFF "-DIGNIS_NGX_ROOT=$PWD/vendor/ngx_sdk" -DVulkan_GLSLANG_VALIDATOR_EXECUTABLE:BOOL=OFF
cmake --build build --config Release --target ignis_rt
python tools/build_shaders.py build/viewport-shaders
python tools/package_addon.py ignis_rt_0.2.1.zip build/Release/ignis_rt.dll ignis_rt_realtime_0.4.0.zip --shaders build/viewport-shaders
blender --factory-startup --command extension validate ignis_rt_realtime_0.4.0.zip
```

The packager verifies the upstream archive's SHA-256, checks the DLL exports and shader source digests, includes the fork's Python code and reopens the ZIP to check all files. If using a single-configuration CMake generator, use the actual path to the Release DLL.

Run the regression tests from the repository root with `python -m unittest discover tests` and NumPy installed. To include the evaluated-mesh test, use Blender's Python.

```powershell
blender -b --factory-startup --python-exit-code 1 --python-expr "import unittest; r=unittest.TextTestRunner().run(unittest.defaultTestLoader.discover('tests')); assert r.wasSuccessful() and not r.skipped"
```

The benchmark runs the packaged add-on in a temporary Blender profile with its own extension directory. It creates a test scene, measures the time between completed viewport renders, prints the results and exits. Pass `--blender "C:\path\to\blender.exe"` if Blender is outside PATH. The first run includes shader compilation before the measurement.

```powershell
python tools/run_benchmark.py ignis_rt_realtime_0.4.0.zip
```

### Verify bounced light in the viewport

The GI test creates a white lamp, red and blue walls, and a canopy. It samples a small area of shadow below the canopy. With primary visibility alone, that area should be black. Moving the lamp between the two walls must change the dominant color in shadow. Switching it off must return the patch to black. The command writes framebuffer captures, display-referred RGB samples and a JSON summary into a new directory.

```powershell
python tools/run_benchmark.py ignis_rt_realtime_0.4.0.zip --gi --output gi-results
```

The timing starts when the script moves the lamp. The response is the first of two consecutive frames reaching the specified fraction of the color change, projected onto the line between settled RGB means. This is a local patch measurement. The separate FPS measurement omits pixel readback.

### Check for light through a wall

Two closed chambers share a continuous floor and a 6 mm partition inside a 12 cm cache cell. The probe samples both sides with direct lighting, uncached indirect lighting, cached indirect lighting and combined lighting, then swaps the light to the opposite chamber. It also checks that the illuminated side stays bright. The reported ratios use display RGB values averaged over ten frames.

```powershell
python tools/run_benchmark.py ignis_rt_realtime_0.4.0.zip --walls --output wall-results
```

### Deploy to Blender

Install the validated ZIP from disk so the Python extension, DLL and three rebuilt SPIR-V modules stay together. If using the developer deployment utility, keep the same SPIR-V files as the matching DLL. Mixing binaries from different versions can disable GI.

## Project Structure

```
ignis-rt/
  include/           # Public headers (C API, config, NRD/DLSS)
  src/vk/            # Vulkan core (context, renderer, RT pipeline, interop)
  shaders/
    include/          # Shared GLSL (BRDF, sampling, sky, tonemapping)
    raygen_blender.rgen  # Main path tracer
    wavefront/        # Compute-based wavefront kernels
  blender/ignis_rt/   # Blender addon (Python)
```

## Known Limitations

- Viewport only. A single native renderer is shared between Blender views.
- Changing texture bindings or the material table can require a staged scene reload. For stale edits, use **Advanced → Reload Scene**.
- The first shader compilation and the first shutdown can take tens of seconds. The driver cache is reused when compatible.
- Fast camera motion and newly visible surfaces can still produce shimmer. The motion of a reflected object can differ from the motion of the reflecting surface.
- No volumetrics (fog, SSS) yet
- No procedural textures on GPU (Noise, Voronoi — use constant color fallback)
- DLAA mode may show noise (RR works best with upscaling)

## Contributing

Contributions welcome! Areas where help is especially valuable:
- Procedural texture GPU implementation
- Volumetrics / subsurface scattering
- Incremental scene updates (add/remove objects without full reload)
- Additional Blender shader node support

## License

[GNU General Public License v3.0](LICENSE)
