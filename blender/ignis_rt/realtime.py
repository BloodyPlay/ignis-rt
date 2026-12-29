"""Viewport timing and resolution policy. No dependencies on Blender or Vulkan."""

import math


def display_size(width, height, limit):
    """Fit the display budget to the viewport without upscaling small regions."""
    scale = min(1.0, limit / max(width, height)) if limit else 1.0
    return tuple(max(2, round(value * scale / 2) * 2) for value in (width, height))


class Motion:
    """Detect navigation before the renderer adds temporal jitter."""

    def __init__(self):
        self.previous = None
        self.last_motion = -math.inf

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
    if props.interactive and moving:
        return 1, 2
    return props.samples_per_pixel, props.max_bounces
