"""An offscreen render target whose pixels are read straight into an array.

The renderer draws into a texture of the frame's size (``Target.texture``,
given to ``pygfx.WgpuRenderer`` as its target): with supersampling it draws
at the larger size inside and scales down on the GPU into this texture, so
only the finished frame crosses to main memory. ``read`` copies the texture
into a buffer the CPU can map, waits for the GPU, and copies the mapped rows
into the caller's array (a frame of a clip, a slot of shared memory): one
copy on the CPU per frame, the buffer kept from frame to frame. ``request``
queues the copy without waiting, so the CPU can work while the GPU renders.
"""

from __future__ import annotations

import numpy as np

ROW_ALIGN = 256  # bytes: a texture-to-buffer copy's rows start at multiples of this

_CHANNELS = {"rgba8unorm-srgb": 4, "rgba8unorm": 4, "r8unorm": 1}


class Target:
    """A ``size`` (width, height) texture of ``format`` to render into and read
    back: ``rgba8unorm-srgb`` (a frame) or ``r8unorm`` (a mask)."""

    def __init__(self, size: tuple[int, int], format: str = "rgba8unorm-srgb") -> None:
        import pygfx as gfx
        import wgpu

        if format not in _CHANNELS:
            raise ValueError(f"unsupported target format {format!r}")
        self.size = (int(size[0]), int(size[1]))
        self.channels = _CHANNELS[format]
        w, h = self.size
        # "physical": the format itself does the sRGB encoding when it has one
        self.texture = gfx.Texture(
            dim=2, size=(w, h, 1), format=format, colorspace="physical",
            usage=wgpu.TextureUsage.COPY_SRC,
        )  # fmt: skip
        self._stride = -(-w * self.channels // ROW_ALIGN) * ROW_ALIGN
        self._buffer = None
        self._pending = None  # the mapping of a queued copy

    @property
    def shape(self) -> tuple[int, ...]:
        w, h = self.size
        return (h, w) if self.channels == 1 else (h, w, self.channels)

    def request(self) -> None:
        """Queue the copy of what was last rendered into the target (after the
        render that is already queued) and return at once: the GPU works on
        while the caller does other things until ``read``."""
        import wgpu
        from pygfx.renderers.wgpu import get_shared
        from pygfx.renderers.wgpu.engine.update import ensure_wgpu_object

        device = get_shared().device
        w, h = self.size
        if self._buffer is None:
            self._buffer = device.create_buffer(
                size=self._stride * h, usage=wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.MAP_READ
            )
        if self._pending is not None:
            self._wait()
            self._buffer.unmap()
        texture = ensure_wgpu_object(self.texture)
        encoder = device.create_command_encoder()
        encoder.copy_texture_to_buffer(
            {"texture": texture, "mip_level": 0, "origin": (0, 0, 0)},
            {"buffer": self._buffer, "offset": 0, "bytes_per_row": self._stride,
             "rows_per_image": h},
            (w, h, 1),
        )  # fmt: skip
        device.queue.submit([encoder.finish()])
        self._pending = self._buffer.map_async("READ")

    def _wait(self) -> None:
        pending, self._pending = self._pending, None
        pending.sync_wait()

    def read(self, out: np.ndarray | None = None, channel: int | None = None) -> np.ndarray:
        """The texture's pixels, (H, W, 4) or (H, W) uint8, written into ``out``
        when given (any array of that shape, also a view); with ``channel``
        only that one, (H, W). Waits for the copy ``request`` queued, or
        queues one now."""
        if self._pending is None:
            self.request()
        self._wait()
        w, h = self.size
        try:
            rows = np.frombuffer(self._buffer.read_mapped(copy=False), np.uint8)
            rows = rows.reshape(h, self._stride)[:, : w * self.channels].reshape(self.shape)
            if channel is not None:
                rows = rows[..., channel]
            if out is None:
                out = rows.copy()
            else:
                np.copyto(out, rows)
        finally:
            self._buffer.unmap()
        return out
