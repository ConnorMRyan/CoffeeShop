"""Draws Crafter's screen with whole-array operations. The pixels are the same as the original's."""
from __future__ import annotations

import numpy as np
from crafter import engine


class FastLocalView(engine.LocalView):
    """``crafter.engine.LocalView``, which copies the ground tile by tile, without the loop."""

    def __init__(self, view: engine.LocalView) -> None:
        self.__dict__.update(view.__dict__)
        self._tiles: dict = {}

    def _ground(self, unit: tuple) -> np.ndarray:
        """One picture for every material, by its number on the world's map."""
        if unit not in self._tiles:
            names = self._world._mat_names
            self._tiles[unit] = np.stack([self._textures.get(names[i], unit)[..., :3] for i in range(len(names))])
        return self._tiles[unit]

    def __call__(self, player, unit) -> np.ndarray:
        ux, uy = unit = int(unit[0]), int(unit[1])
        (gx, gy), (w, h) = self._grid.tolist(), self._area.tolist()
        left, top = (int(p) - int(o) for p, o in zip(player.pos, self._offset))
        x0, x1, y0, y1 = max(0, left), min(w, left + gx), max(0, top), min(h, top + gy)

        canvas = np.full((gx * ux, gy * uy, 3), 127, np.uint8)
        ground = self._ground(unit)[self._world._mat_map[x0:x1, y0:y1]]
        ground = ground.transpose(0, 2, 1, 3, 4).reshape((x1 - x0) * ux, (y1 - y0) * uy, 3)
        canvas[(x0 - left) * ux:(x1 - left) * ux, (y0 - top) * uy:(y1 - top) * uy] = ground

        here = self._world._obj_map[x0:x1, y0:y1]
        for x, y in zip(*(i.tolist() for i in here.nonzero())):
            texture = self._textures.get(self._world._objects[here[x, y]].texture, unit)
            engine._draw_alpha(canvas, ((x + x0 - left) * ux, (y + y0 - top) * uy), texture)

        canvas = self._light(canvas, self._world.daylight)
        return self._sleep(canvas) if player.sleeping else canvas


def speed_up(env) -> None:
    """Make a ``crafter.Env`` draw faster, and skip the map of object types that we don't use."""
    env._local_view = FastLocalView(env._local_view)
    env._sem_view = lambda: None
