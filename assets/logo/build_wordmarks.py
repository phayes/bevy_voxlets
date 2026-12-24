"""Render four versions of the LODlets lettering on a transparent background.

Edit the function named after a version, then run this from the repository root.

    /Applications/Blender.app/Contents/MacOS/Blender --background --factory-startup \
        --python assets/logo/build_wordmarks.py

Each version gets a PNG in `assets/logo/wordmarks/`. Triangles form “LOD”
and small cubes form “lets”. Choose a version by name with `--only`.

    classic     Mix green, orange and pink cubes.
    detail      Grow the triangles from L to D, then scatter cubes across the D.
    creature    Give the capitals feet and the O leafy arms and a treetop.
    leafy       Use green cubes and sprout leaves from the L and D.

Append `--` followed by any of these options to the command above.

    --only NAME        Render just the named version.
    --scale 0.4        Preview at 40% of the full width and height.
    --samples 16       Use 16 samples per pixel instead of 32 for a faster preview.
    --out DIR          Save the PNGs in the folder you choose.
"""

import argparse
import math
import random
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_logo as logo  # noqa: E402

# Adjust the angle to show more or less of each letter’s right side.
TURN = Matrix.Rotation(math.radians(-17), 4, "Z")
WIDTH = 2000

# `TALL` sets the capital height and `THICK` sets the width of each stroke.
TALL = 3.64
THICK = 0.88


class Word:
    """Arrange letters in order. Keep `seed` fixed to repeat the colour pattern."""

    def __init__(self, seed, line=0.036):
        self.rng = random.Random(seed)
        self.line = line
        self.sketches = []
        self.x = 0.0

    def letter(self, name, width, gap, rise=0.0):
        """Return a sketch for the next letter, leaving `gap` after it.

        Draw from left to right along `x` (0 to `width`). Height `z` starts at
        the bottom of the letter. Negative `y` brings details forward.
        Increase `rise` to lift the whole letter.
        """
        middle = Matrix.Translation((width / 2, 0, 0))
        place = Matrix.Translation((self.x, 0, rise)) @ middle @ TURN @ middle.inverted()
        sketch = self._add(name, place)
        self.x += width + gap
        return sketch

    def extra(self, name, x):
        """Place a decoration facing forward at `x` from the word’s left edge."""
        return self._add(name, Matrix.Translation((x, 0, 0)))

    def _add(self, name, place):
        sketch = logo.Sketch(f"{len(self.sketches)} {name}", place, self.line)
        self.sketches.append(sketch)
        return sketch


# ---------------------------------------------------------------------------
# Triangle-mesh letters
# ---------------------------------------------------------------------------


def stroke(sketch, rng, path, width, lanes=1, creases=0.8, dots=2.1, depth=0.7, closed=False):
    """Draw a stroke of the given width through the `(x, z)` points in `path`.

    Space points at least half a stroke width apart near bends. Set `closed`
    to join the ends. Increase `lanes` for more triangles across the stroke.
    `creases` and `dots` scale the dividing lines and corner dots relative
    to the sketch’s line thickness. `depth` sets the thickness front to back.
    """
    points = [Vector((x, z)) for x, z in path]
    count = len(points)

    # Limit how far sharp corners can stick out.
    left, right = [], []
    for i, p in enumerate(points):
        before = points[i - 1] if i or closed else None
        after = points[(i + 1) % count] if i < count - 1 or closed else None
        normals = [
            Vector((-(b - a).y, (b - a).x)).normalized()
            for a, b in ((before, p), (p, after))
            if a is not None and b is not None
        ]
        across = sum(normals, Vector((0, 0))).normalized()
        across *= min(1.5, 1 / max(0.1, across.dot(normals[0]))) * width / 2
        left.append(p + across)
        right.append(p - across)

    # Divide only the front into strips of triangles.
    rails = [[r.lerp(l, k / lanes) for l, r in zip(left, right)] for k in range(lanes + 1)]
    corners = [Vector((p.x, -depth / 2, p.y)) for rail in rails for p in rail]
    corners += [Vector((p.x, depth / 2, p.y)) for p in right + left]
    front = [range(k * count, (k + 1) * count) for k in range(lanes + 1)]
    rf, lf = front[0], front[-1]
    rb, lb = (range(k * count, (k + 1) * count) for k in (lanes + 1, lanes + 2))

    # Pair a light triangle with a dark one so the pattern stays visible.
    browns = [logo.rgb(c) for c in logo.BROWNS]
    light, dark = browns[0::2][:2], [browns[1], browns[3], browns[4]]
    faces, colours = [], []
    for i in range(count if closed else count - 1):
        j = (i + 1) % count
        for k, (r, l) in enumerate(zip(front, front[1:])):
            if (i + k) % 2:
                pair = (r[i], r[j], l[j]), (r[i], l[j], l[i])
            else:
                pair = (r[j], l[j], l[i]), (r[i], r[j], l[i])
            for face, pool in zip(pair, (light, dark)):
                faces.append(face)
                colours.append(rng.choice(pool))
        for wall in ((rf[j], rf[i], rb[i], rb[j]), (lf[i], lf[j], lb[j], lb[i])):
            faces.append(wall)
            colours.append(browns[4])
    if not closed:
        faces += [(*rf[:1], *(f[0] for f in front[1:]), lb[0], rb[0])]
        faces += [(*(f[-1] for f in reversed(front)), rb[-1], lb[-1])]
        colours += [browns[4]] * 2

    sketch.solid(corners, faces, colours, contrast=0.6, outline=1.25, creases=creases)
    for corner in corners[: (lanes + 1) * count]:
        sketch.dot(corner, dots)


def line_points(start, end, steps):
    """Split a straight line into `steps` equal parts and return all endpoints."""
    a, b = Vector(start), Vector(end)
    return [tuple(a.lerp(b, i / steps)) for i in range(steps + 1)]


def arc(cx, cz, rx, rz, start, end, steps):
    """Trace part of an oval. Angles run from 0° at the right to 90° at the top."""
    angles = [math.radians(start + (end - start) * i / steps) for i in range(steps + 1)]
    return [(cx + rx * math.cos(a), cz + rz * math.sin(a)) for a in angles]


def mesh_l(word, gap=0.30, steps=(4, 2), **style):
    """Draw the L. `steps` divides the upright and base into segments, in that order."""
    low = THICK / 2
    sketch = word.letter("L", 2.1, gap)
    stem = line_points((low, TALL), (low, low), steps[0])
    base = line_points((low, low), (2.1, low), steps[1])
    stroke(sketch, word.rng, stem + base[1:], THICK, **style)
    return sketch


def mesh_o(word, gap=0.38, steps=10, **style):
    """Draw an O around a smiling face. Increase `steps` for a rounder O."""
    low, middle = THICK / 2, TALL / 2
    sketch = word.letter("O", 3.3, gap)
    path = arc(1.65, middle, 1.65 - low, middle - low, 90, 450, steps)[:-1]
    stroke(sketch, word.rng, path, THICK, closed=True, **style)
    add_face(sketch, 1.65, middle, 0.90, 1.02, 1.38)
    return sketch


def mesh_d(word, gap=0.58, steps=(3, 5), **style):
    """Draw the D. `steps` divides the straight side and the curve into segments."""
    low, middle = THICK / 2, TALL / 2
    sketch = word.letter("D", 2.8, gap)
    bowl = arc(1.15, middle, 2.8 - low - 1.15, middle - low, -90, 90, steps[1])
    stem = line_points((low, TALL - low), (low, low), steps[0])
    stroke(sketch, word.rng, stem + bowl, THICK, closed=True, **style)
    return sketch


def add_face(sketch, cx, cz, rx, rz, scale):
    """Draw a face at `(cx, cz)` with half-width `rx` and half-height `rz`."""
    frame = Matrix(((1, 0, 0, cx), (0, 0, -1, -0.44), (0, 1, 0, cz), (0, 0, 0, 1)))
    logo.plate(sketch, frame, logo.ellipse(0, 0, rx, rz), 0.02, logo.FACE, line=1.0)
    spec = logo.Creature("face", [], 0, face_scale=scale, eye_scale=1.25)
    logo.build_face(sketch, spec, frame @ Matrix.Translation((0, 0.03 * scale, 0.03)))


# ---------------------------------------------------------------------------
# Voxel letters
# ---------------------------------------------------------------------------

# Draw each letter from top to bottom. Use `X` for a cube and `.` for a gap.
VOXELS = {
    "l": ["X", "X", "X", "X", "X", "X", "X"],
    "e": ["XXX", "X.X", "XXX", "X..", "XXX"],
    "t": [".X.", "XXX", ".X.", ".X.", ".X.", ".XX"],
    "s": ["XXX", "X..", "XXX", "..X", "XXX"],
}


def voxel_lets(word, palettes, cube=0.52, gap=0.34, rise=0.0):
    """Build “lets” and return one sketch per letter for adding decorations.

    Supply four colour lists in letter order. `cube` sets the grid spacing.
    """
    sketches = []
    for name, palette in zip("lets", palettes):
        rows = VOXELS[name]
        colours = [logo.rgb(c) for c in palette]
        sketch = word.letter(name, len(rows[0]) * cube, gap, rise)
        for r, row in enumerate(reversed(rows)):
            for c, cell in enumerate(row):
                if cell == "X":
                    # Vary the depth so neighbouring cubes stand out.
                    nudge = word.rng.uniform(-0.16, 0.16)
                    centre = Vector((c + 0.5, nudge, r + 0.5)) * cube
                    colour = word.rng.choice(colours)
                    logo.add_cube(sketch, centre, cube * 0.97, Matrix.Identity(3), colour)
        sketches.append(sketch)
    return sketches


# ---------------------------------------------------------------------------
# Ornaments
# ---------------------------------------------------------------------------


def flower(sketch, x, z, size, spin=0):
    """Place a flower in front of the letter at `(x, z)`. Set `spin` in degrees."""
    towards_camera = sketch.place.to_3x3().inverted() @ -logo.VIEW
    centre = Vector((x, -0.3, z)) + towards_camera * 1.2
    logo.build_flower(sketch, centre, size, spin)


def sprout(sketch, x, z, size=0.80):
    """Grow two leaves from `(x, z)` on the letter."""
    for angle, length in ((38, 1.0), (128, 0.85)):
        logo.leaf(sketch, (x, -0.1, z), math.radians(angle), size * length, size * 0.30)


def foot(sketch, rng, x, side):
    """Add a foot at `x`. Set `side` to -1 to point left or 1 to point right."""
    browns = [logo.rgb(c) for c in logo.BROWNS]
    corners = [(dx, dy, 0.08) for dx in (-0.24, 0.24) for dy in (-0.22, 0.22)]
    corners += [(dx, dy, -0.42) for dx in (-0.28, 0.28) for dy in (-0.26, 0.26)]
    corners.append((side * 0.66, -0.50, -0.42))
    points, faces = logo.convex_hull([Vector(p) + Vector((x, 0, 0)) for p in corners])
    colours = [rng.choice(browns) for _ in faces]
    sketch.solid(points, faces, colours, contrast=0.8, outline=1.2, creases=0.7)


# ---------------------------------------------------------------------------
# The options
# ---------------------------------------------------------------------------

MIXED = [logo.GREEN_CROWN, logo.ORANGE_CROWN, logo.PINK_CROWN, logo.GREEN_CROWN]


def classic():
    word = Word(seed=4)
    first = mesh_l(word)
    mesh_o(word)
    mesh_d(word)
    lets = voxel_lets(word, MIXED)
    flower(first, 1.75, 0.80, 0.36, 10)
    flower(lets[0], 0.26, 3.50, 0.36, 10)
    flower(lets[3], 1.50, 0.12, 0.32, -8)
    return word.sketches


def detail():
    word = Word(seed=4)
    mesh_l(word, steps=(7, 3), lanes=3, creases=0.5, dots=1.1)
    mesh_o(word, steps=14, lanes=2, creases=0.65, dots=1.6)
    last = mesh_d(word, gap=1.05, steps=(1, 4), creases=0.9, dots=2.6)

    # Each loose cube beside the D has a horizontal position, height and size.
    colours = [logo.rgb(c) for c in logo.GREEN_CROWN]
    loose = [(2.40, 3.12, 0.50), (3.00, 3.36, 0.36), (2.70, 2.42, 0.54), (3.28, 2.76, 0.42)]
    loose += [(2.78, 1.66, 0.50), (3.34, 2.06, 0.30), (2.50, 0.92, 0.46), (3.16, 1.16, 0.34)]
    for x, z, size in loose:
        # Keep the back of each cube just in front of the D.
        centre = Vector((x, -0.42 - size / 2, z))
        logo.add_cube(last, centre, size, Matrix.Identity(3), word.rng.choice(colours))
    voxel_lets(word, MIXED)
    return word.sketches


def creature():
    word = Word(seed=4)
    first = mesh_l(word, gap=0.62)
    middle = word.x + 1.65
    ring = mesh_o(word, gap=0.80)
    last = mesh_d(word)
    lets = voxel_lets(word, MIXED, cube=0.58, rise=-0.42)

    # Match the soles to the bottom of the lowercase letters.
    for sketch, places in ((first, (0.45, 1.70)), (ring, (1.10, 2.20)), (last, (0.45, 1.85))):
        for x, side in zip(places, (-1, 1)):
            foot(sketch, word.rng, x, side)

    # Centre the arms and treetop on the O.
    spec = logo.Creature(
        "crown",
        logo.GREEN_CROWN,
        seed=3,
        chin=(1.95, 1.75),
        crown_height=TALL - 0.20,
        crown_size=(1.75, 1.05, 1.15),
        cube=0.52,
        fringe=TALL - 0.82,
        droop=0.35,
        flowers=[(-0.40, 0.35), (0.45, 0.20)],
        flower_size=0.34,
        arm_width=1.4,
        arm_length=0.85,
    )
    body = word.extra("creature", middle)
    for side in (-1, 1):
        logo.build_arm(body, spec, side, 1.3)
    logo.build_crown(body, spec, random.Random(3))
    flower(lets[3], 1.45, 2.70, 0.34, -8)
    return word.sketches


def leafy():
    word = Word(seed=4)
    first = mesh_l(word)
    mesh_o(word)
    last = mesh_d(word)
    lets = voxel_lets(word, [logo.GREEN_CROWN] * 4)
    sprout(first, 0.50, TALL)
    sprout(last, 0.95, TALL)
    flower(lets[0], 0.26, 3.50, 0.38, 10)
    flower(lets[2], 1.30, 0.26, 0.32, -8)
    flower(lets[3], 1.35, 2.40, 0.34, 6)
    return word.sketches


OPTIONS = {"classic": classic, "detail": detail, "creature": creature, "leafy": leafy}


def parse_arguments():
    parser = argparse.ArgumentParser(prog="build_wordmarks.py")
    parser.add_argument("--only", choices=list(OPTIONS))
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "wordmarks")
    own = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    return parser.parse_args(own)


def main():
    options = parse_arguments()
    options.out.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    materials = (logo.make_material("Body", True), logo.make_material("Lines", False))
    for name, build in OPTIONS.items():
        if options.only in (None, name):
            scene = logo.make_scene(name, build(), materials, WIDTH, False, 0.012)
            logo.set_render(scene, options.samples, options.scale)
            scene.render.filepath = str(options.out / f"{name}.png")
            bpy.ops.render.render(write_still=True, scene=name)


if __name__ == "__main__":
    main()
