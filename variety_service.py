"""
Rule 9 - Brick variety pass (optional).

Finds same-size bricks that touch (side by side or stacked) and re-tiles the exact studs they cover
with a mix of different sizes, e.g. 2x2 + 2x2 -> 2x3 + 1x2 or 2x3 + 1x1 + 1x1.

Only bricks from the existing catalog are used, so every part stays a real LEGO part.
The covered studs never change, so the model shape stays identical. A swap is accepted
only if it lowers the number of same-size contacts and does NOT:
  - break any connection path between surrounding bricks,
  - add overhanging / hanging bricks or single-stud pivots,
  - reduce the number of bricks that bridge two bricks below,
  - exceed the extra-brick budget.
"""
import random

SIDES = ((1, 0), (-1, 0), (0, 1), (0, -1))
MAX_PIECES = 4        # Max bricks used to re-tile one patch
MAX_TILINGS = 400     # Search limit per patch
EXTRA_BRICK_COST = 0.35


def _world(b):
    return [(b["x"] + ox, b["y"] + oy) for ox, oy in b["cells"]]


def _tilings(cells, shapes, z):
    """Enumerates exact tilings of a stud patch with up to MAX_PIECES catalog bricks."""
    found = []

    def fill(left, placed):
        if len(found) >= MAX_TILINGS:
            return
        if not left:
            found.append(list(placed))
            return
        if len(placed) == MAX_PIECES:
            return
        cx, cy = min(left)
        for name, _, _, s_cells, verts, color in shapes:
            ox0, oy0 = min(s_cells)
            x, y = cx - ox0, cy - oy0
            used = {(x + ox, y + oy) for ox, oy in s_cells}
            if used <= left:
                placed.append({"x": x, "y": y, "z": z, "name": name,
                               "cells": s_cells, "verts": verts, "base_color": color})
                fill(left - used, placed)
                placed.pop()

    fill(frozenset(cells), [])
    return found


class _Assembly:
    def __init__(self, bricks, nx, ny, nz):
        self.dims = (nx, ny, nz)
        self.bricks = dict(enumerate(bricks))
        self.next_id = len(bricks)
        self.at = {}
        for i, b in self.bricks.items():
            for x, y in _world(b):
                self.at[x, y, b["z"]] = i

    def layer_ids(self, ids, dz):
        out = set()
        for i in ids:
            b = self.bricks[i]
            for x, y in _world(b):
                j = self.at.get((x, y, b["z"] + dz))
                if j is not None:
                    out.add(j)
        return out

    def side_ids(self, i):
        b = self.bricks[i]
        out = {self.at.get((x + dx, y + dy, b["z"])) for x, y in _world(b) for dx, dy in SIDES}
        return out - {None, i}

    def swap(self, old_ids, new_bricks):
        """Replaces bricks in place and returns (new_ids, undo_data)."""
        old = {i: self.bricks.pop(i) for i in old_ids}
        new_ids = []
        for b in new_bricks:
            i, self.next_id = self.next_id, self.next_id + 1
            self.bricks[i] = b
            new_ids.append(i)
            for x, y in _world(b):
                self.at[x, y, b["z"]] = i
        return new_ids, old

    def undo(self, new_ids, old):
        for i in new_ids:
            del self.bricks[i]
        for i, b in old.items():
            self.bricks[i] = b
            for x, y in _world(b):
                self.at[x, y, b["z"]] = i

    def repeats(self, ids):
        """Same-size contacts (side by side or stacked) that involve the given bricks."""
        pairs = set()
        for i in ids:
            touching = self.side_ids(i) | self.layer_ids([i], 1) | self.layer_ids([i], -1)
            for j in touching:
                if self.bricks[i]["name"] == self.bricks[j]["name"]:
                    pairs.add((min(i, j), max(i, j)))
        return len(pairs)

    def weaknesses(self, ids):
        """(unstable bricks, single-stud pivots) among the given bricks."""
        unstable = pivots = 0
        for i in ids:
            b = self.bricks[i]
            z = b["z"]
            if z == 0:
                continue
            below = sum((x, y, z - 1) in self.at for x, y in _world(b))
            above = sum((x, y, z + 1) in self.at for x, y in _world(b))
            unstable += below / len(b["cells"]) < 0.5
            pivots += below + above == 1
        return unstable, pivots

    def bridges(self, ids):
        return sum(len(self.layer_ids([i], -1)) >= 2 for i in ids)

    def links(self, ids):
        """Groups of outside bricks (or 'ground') that the given bricks hold together."""
        groups = []
        for i in ids:
            g = self.layer_ids([i], 1) | self.layer_ids([i], -1)
            if self.bricks[i]["z"] == 0:
                g.add("ground")
            if not g:
                return None  # Brick is attached to nothing
            merged = set(g)
            rest = []
            for h in groups:
                if h & merged:
                    merged |= h
                else:
                    rest.append(h)
            groups = rest + [merged]
        return groups


def _mirror(b, nx, ny, fx, fy, shape_by_cells):
    """Mirrors a brick across the model's X and/or Y centre plane."""
    cells = {((nx - 1 - x) if fx else x, (ny - 1 - y) if fy else y) for x, y in _world(b)}
    x0, y0 = min(c[0] for c in cells), min(c[1] for c in cells)
    name, s_cells, verts, color = shape_by_cells[frozenset((x - x0, y - y0) for x, y in cells)]
    return {"x": x0, "y": y0, "z": b["z"], "name": name,
            "cells": s_cells, "verts": verts, "base_color": color}


def _mirrored_patches(asm, patch, sym_x, sym_y):
    """Returns [(fx, fy, ids)] of mirrored copies, or None if a copy partly overlaps the patch."""
    nx, ny, _ = asm.dims
    z = asm.bricks[patch[0]]["z"]
    cells = {c for i in patch for c in _world(asm.bricks[i])}
    seen, out = [cells], []
    for fx, fy in ((True, False), (False, True), (True, True)):
        if (fx and not sym_x) or (fy and not sym_y):
            continue
        m = {((nx - 1 - x) if fx else x, (ny - 1 - y) if fy else y) for x, y in cells}
        if m in seen:
            if m == cells:
                return None  # Patch sits on the symmetry plane: leave it untouched
            continue
        if any(m & s for s in seen):
            return None
        ids = {asm.at.get((x, y, z)) for x, y in m}
        if None in ids or {c for i in ids for c in _world(asm.bricks[i])} != m:
            continue  # Model is not mirrored here, so change this side only
        seen.append(m)
        out.append((fx, fy, ids))
    return out


def diversify_bricks(raw_bricks, grid_dims, shapes, sym_x=False, sym_y=False,
                     max_extra=0.10, seed=7, max_rounds=6):
    """
    Returns (bricks, stats). `max_extra` is the allowed growth in brick count (0.10 = +10%).
    The same seed always gives the same result.
    """
    nx, ny, nz = grid_dims
    asm = _Assembly(raw_bricks, nx, ny, nz)
    rng = random.Random(seed)
    shape_by_cells = {frozenset(s[3]): (s[0], s[3], s[4], s[5]) for s in shapes}
    shapes = list({frozenset(s[3]): s for s in shapes}.values())
    limit = int(len(raw_bricks) * (1 + max_extra))
    before = asm.repeats(list(asm.bricks))
    cache, swaps = {}, 0

    for _ in range(max_rounds):
        changed = False
        order = sorted(asm.bricks)
        rng.shuffle(order)  # Spreads the extra-brick budget over the whole model
        for i in order:
            if i not in asm.bricks:
                continue
            name = asm.bricks[i]["name"]
            stacked = asm.layer_ids([i], 1) | asm.layer_ids([i], -1)
            is_stacked = any(asm.bricks[k]["name"] == name for k in stacked)
            # Same-size neighbours first; if the repeat is vertical, any side neighbour can help
            partners = sorted(asm.side_ids(i), key=lambda k: (asm.bricks[k]["name"] != name, k))
            for j in partners:
                if asm.bricks[j]["name"] != name and not is_stacked:
                    continue
                mirrors = _mirrored_patches(asm, [i, j], sym_x, sym_y)
                if mirrors is None:
                    continue
                old_ids = {i, j}.union(*(ids for _, _, ids in mirrors))
                z = asm.bricks[i]["z"]
                above = asm.layer_ids(old_ids, 1)
                old_cost = asm.repeats(old_ids)
                old_weak = asm.weaknesses(old_ids)
                old_bridge = asm.bridges(old_ids) + asm.bridges(above)
                old_links = asm.links(old_ids)

                cells = [c for k in (i, j) for c in _world(asm.bricks[k])]
                x0, y0 = min(c[0] for c in cells), min(c[1] for c in cells)
                key = frozenset((x - x0, y - y0) for x, y in cells)
                if key not in cache:
                    cache[key] = [t for t in _tilings(key, shapes, 0)
                                  if len({b["name"] for b in t}) > 1]

                best = None
                for t in cache[key]:
                    new = [{**b, "x": b["x"] + x0, "y": b["y"] + y0, "z": z} for b in t]
                    for fx, fy, _ids in mirrors:
                        new += [_mirror(b, nx, ny, fx, fy, shape_by_cells) for b in new[:len(t)]]
                    grow = len(new) - len(old_ids)
                    if len(asm.bricks) + grow > limit:
                        continue
                    new_ids, old = asm.swap(old_ids, new)
                    score = asm.repeats(new_ids) - old_cost + EXTRA_BRICK_COST * grow
                    ok = score < 0
                    if ok:
                        weak = asm.weaknesses(new_ids)
                        links = asm.links(new_ids)
                        ok = (weak[0] <= old_weak[0] and weak[1] <= old_weak[1]
                              and asm.bridges(new_ids) + asm.bridges(above) >= old_bridge
                              and links is not None and old_links is not None
                              and all(any(g <= h for h in links) for g in old_links))
                    asm.undo(new_ids, old)
                    rank = (score, rng.random())
                    if ok and (best is None or rank < best[0]):
                        best = (rank, new)
                if best:
                    asm.swap(old_ids, best[1])
                    swaps += 1
                    changed = True
                    break
        if not changed:
            break

    bricks = sorted(asm.bricks.values(), key=lambda b: (b["z"], b["x"], b["y"]))
    return bricks, {
        "swaps": swaps,
        "repeats_before": before,
        "repeats_after": asm.repeats(list(asm.bricks)),
        "bricks_before": len(raw_bricks),
        "bricks_after": len(bricks),
    }
