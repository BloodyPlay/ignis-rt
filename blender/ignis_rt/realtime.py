"""Viewport timing and resolution policy. No dependencies on Blender or Vulkan."""

import math


TARGET_EDGE = 896
TARGET_DLSS = 2  # Performance


def display_settings(props):
    """Keep the original scene settings intact while the 60 FPS profile is on."""
    if getattr(props, 'target_60', False):
        return TARGET_DLSS, TARGET_EDGE
    return int(props.dlss_quality), int(props.display_limit)


def display_size(width, height, limit):
    """Fit the display budget to the viewport without upscaling small regions."""
    scale = min(1.0, limit / max(width, height)) if limit else 1.0
    return tuple(max(2, round(value * scale / 2) * 2) for value in (width, height))


def light_jump(previous, current, cell):
    """Detect discontinuities in the renderer's 16-float local-light records."""
    if previous is None or len(previous) != len(current):
        return True
    for i in range(0, len(current), 16):
        if math.dist(previous[i:i+3], current[i:i+3]) > max(0.25, 4 * cell):
            return True
        # Compare emitted RGB rather than a derived global brightness so
        # turning off one lamp in a large rig is still detected.
        for k in (4, 5, 6):
            a = previous[i+k] * previous[i+7]
            b = current[i+k] * current[i+7]
            if abs(a - b) > 0.25 * max(abs(a), abs(b), 1e-6):
                return True
        if math.dist(previous[i+8:i+11], current[i+8:i+11]) > 0.25:
            return True
    return False


class Motion:
    """Detect navigation before the renderer adds temporal jitter."""

    def __init__(self):
        self.previous = None
        self.last_motion = -math.inf
        self.last_relight = -math.inf
        self.gi_state = None
        self.lights = None
        self.sun = None
        self.still_frames = 0
        self.last_display = None

    def accumulate(self, enabled, changed, signature, moving=False):
        """Bound moving history to the reprojected previous image."""
        if not enabled or changed or self.last_display != signature:
            self.still_frames = 0
        elif moving:
            self.still_frames = min(2, self.still_frames + 1)
        else:
            self.still_frames = min(250, self.still_frames + 1)
        self.last_display = signature
        return self.still_frames

    def relight(self, now, props, world, lighting, geometry, lights, sun):
        """Invalidate surface lighting independently from DLSS camera history."""
        state = (props.surface_gi, props.surface_gi_size, props.indirect_only,
                 props.debug_view, props.backface_culling, props.hybrid_rasterization, world)
        settings = self.gi_state != state
        self.gi_state = state
        # A discrete lighting switch must not leave the old image on screen.
        # During a drag keep motion vectors and temporal denoising alive.
        reset_image = settings
        if lighting:
            reset_image |= (now - self.last_relight > 0.2 or sun != self.sun or
                            light_jump(self.lights, lights, props.surface_gi_size))
            self.last_relight = now
        self.lights, self.sun = lights, sun
        # For a continuous light animation, favor new samples without
        # discarding visibility and all previously lit cells on every frame.
        history = props.surface_gi_history
        if now - self.last_relight < 0.15:
            history = min(history, 2)
        return reset_image or geometry, reset_image, history

    def update(self, now, camera, frame, navigating, changed, hold):
        view = tuple(camera["view"])
        projection = tuple(camera["proj"])
        current = view + projection
        cut = False
        moving = navigating or changed
        if self.previous is not None:
            old, old_frame = self.previous
            moving |= frame != old_frame or any(
                abs(a - b) > 1e-6 for a, b in zip(current, old))
            # A change in projection type, an abrupt turn (>60 degrees)
            # or a timeline jump invalidates the reprojection history.
            forward_dot = sum(view[i] * old[i] for i in (2, 6, 10))
            cut = (abs(projection[15] - old[31]) > 0.5 or
                   forward_dot < 0.5 or abs(frame - old_frame) > 2)
        self.previous = current, frame
        if moving:
            self.last_motion = now
        return moving or now - self.last_motion < hold, cut


def sampling(props, moving):
    if getattr(props, 'target_60', False) or (props.interactive and moving):
        return 1, 2
    return props.samples_per_pixel, props.max_bounces
