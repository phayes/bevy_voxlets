"""Render the three-tree logo and the square icon as transparent PNGs.

Edit `logo_sketches()` or `icon_sketches()` to change individual trees.
To render again, run this command from the repository root.

    /Applications/Blender.app/Contents/MacOS/Blender --background --factory-startup \
        --python assets/logo/build_logo.py

Blender writes `logo.png` and `icon.png` beside this script. Append `--`
followed by any of these options to the command above.

    --blend            Save both scenes in `logo.blend` for editing in Blender.
    --only logo|icon   Render just the logo or just the icon.
    --scale 0.4        Preview at 40% of the full width and height.
    --samples 16       Use 16 samples per pixel instead of 32 for a faster preview.
    --out DIR          Save all output in the folder you choose.
"""

import argparse
import math
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix, Vector

# ---------------------------------------------------------------------------
# Shared logo and wordmark colours in `#RRGGBB` format (red, green, blue)
# ---------------------------------------------------------------------------

LINE = "#3b1a0e"
BROWNS = ["#d98a3d", "#b5652b", "#f0a648", "#c4762f", "#a65a28"]
BARK = "#a65a28"
FACE = "#fbcf8e"
CHEEK = "#f79a7c"
EYE = "#2f140b"
MOUTH = "#7a2418"
TONGUE = "#f4796b"
LEAF = "#86cc2e"
PETAL = "#fffaf0"
POLLEN = "#ffc21f"

ORANGE_CROWN = ["#ff9d26", "#ffb03a", "#fb8a1c", "#ffa62e"]
GREEN_CROWN = ["#35b552", "#2ba54a", "#43c25c", "#3dbb58", "#b4e23a"]
PINK_CROWN = ["#ff9dba", "#ffb3c8", "#f988ab", "#ffa8c0"]


# Raise `ELEVATION` to see more of the tops of the cubes.
ELEVATION = math.radians(15)
VIEW = Vector((0, math.cos(ELEVATION), -math.sin(ELEVATION)))
SCREEN_UP = Vector((0, math.sin(ELEVATION), math.cos(ELEVATION)))
LIGHT = Vector((-0.50, -0.42, 0.76)).normalized()


def rgb(hex_colour):
    """Convert a code like `#ff9d26` to the colour values Blender uses for shading."""
    channels = [int(hex_colour[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    return Vector(
        [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    )


def shade(colour, normal, contrast=1.0):
    """Shade a surface according to how directly it faces the upper-left light.

    Set `contrast` to 0 to keep the original colour.
    """
    lit = 0.5 + 0.5 * normal.dot(LIGHT)
    shadow, light = Vector((0.50, 0.34, 0.34)), Vector((1.16, 1.18, 1.22))
    tint = shadow.lerp(light, lit)
    tint = Vector((1, 1, 1)).lerp(tint, contrast)
    return Vector([min(1.0, c * t) for c, t in zip(colour, tint)])


# ---------------------------------------------------------------------------
# Geometry collection
# ---------------------------------------------------------------------------


class Sketch:
    """Group the coloured surfaces and lines of one tree or letter.

    Draw relative to the object’s own origin. `place` positions the whole
    object in the scene. List each surface’s corners anticlockwise as
    seen from outside so the shading and outlines appear on the right side.
    """

    def __init__(self, name, place, line):
        self.name = name
        self.place = place
        self.size = place.to_scale().x
        self.line = line
        self.fill = ([], [], [])
        self.ink = ([], [], [])
        self.balls = set()

    def _add(self, target, points, faces, colours):
        verts, all_faces, all_colours = target
        start = len(verts)
        verts.extend(points)
        all_faces.extend([tuple(start + i for i in f) for f in faces])
        all_colours.extend(colours)

    def solid(self, points, faces, colours, contrast=1.0, outline=1.0, creases=0.0):
        """Fill and outline a shape. Each face lists corner numbers in `points`.

        Pass one colour from `rgb()` or a list with one colour per face.
        `outline` scales the outer line and `creases` scales the lines between
        visible faces. Set either to 0 to hide those lines.
        """
        world = [self.place @ Vector(p) for p in points]
        if isinstance(colours, Vector):
            colours = [colours] * len(faces)

        normals = [polygon_normal([world[i] for i in f]) for f in faces]
        shaded = [shade(c, n, contrast) for c, n in zip(colours, normals)]
        self._add(self.fill, world, faces, shaded)

        # An edge between two faces that point towards the camera is an inner line.
        towards = [n.dot(VIEW) < -1e-6 for n in normals]
        sides = {}
        for index, face in enumerate(faces):
            for a, b in zip(face, face[1:] + face[:1]):
                sides.setdefault((min(a, b), max(a, b)), []).append(towards[index])
        for (a, b), seen in sides.items():
            if not any(seen):
                continue
            on_silhouette = len(seen) == 1 or not all(seen)
            width = outline if on_silhouette else creases
            if width:
                self._stroke(world[a], world[b], width * self.line * self.size)

    def stroke(self, points, width=1.0, colour=LINE):
        """Connect the points with a round-ended line. `width` scales its thickness."""
        world = [self.place @ Vector(p) for p in points]
        for a, b in zip(world, world[1:]):
            self._stroke(a, b, width * self.line * self.size, colour)

    def dot(self, point, width, colour=LINE):
        """Mark a point with a dot. A `width` of 2 makes it twice as wide as a line."""
        self._ball(self.place @ Vector(point), width * self.line * self.size, colour)

    def _stroke(self, a, b, radius, colour=LINE):
        direction = b - a
        if direction.length < 1e-6:
            return
        side = direction.orthogonal().normalized()
        other = direction.normalized().cross(side)
        steps = 10
        ring = [
            (side * math.cos(t) + other * math.sin(t)) * radius
            for t in (2 * math.pi * i / steps for i in range(steps))
        ]
        points = [a + r for r in ring] + [b + r for r in ring]
        faces = [(i, (i + 1) % steps, (i + 1) % steps + steps, i + steps) for i in range(steps)]
        self._add(self.ink, points, faces, [rgb(colour)] * steps)
        self._ball(a, radius, colour)
        self._ball(b, radius, colour)

    def _ball(self, centre, radius, colour):
        # Round a shared line end only once.
        key = (*(round(c, 4) for c in centre), round(radius, 4), colour)
        if key in self.balls:
            return
        self.balls.add(key)
        points, faces = BALL
        self._add(
            self.ink, [centre + p * radius for p in points], faces, [rgb(colour)] * len(faces)
        )


def polygon_normal(points):
    normal = Vector((0, 0, 0))
    for a, b in zip(points, points[1:] + points[:1]):
        normal += a.cross(b)
    return normal.normalized()


def unit_ball():
    mesh = bmesh.new()
    bmesh.ops.create_icosphere(mesh, subdivisions=2, radius=1.0)
    mesh.verts.ensure_lookup_table()
    points = [v.co.copy() for v in mesh.verts]
    faces = [tuple(v.index for v in f.verts) for f in mesh.faces]
    mesh.free()
    return points, faces


BALL = unit_ball()


def convex_hull(points):
    """Return the points and triangles of a tight outer shell around the shape."""
    mesh = bmesh.new()
    for p in points:
        mesh.verts.new(p)
    bmesh.ops.convex_hull(mesh, input=mesh.verts)
    mesh.normal_update()
    mesh.verts.index_update()
    centre = sum((v.co for v in mesh.verts), Vector()) / len(mesh.verts)
    out = [v.co.copy() for v in mesh.verts]
    faces = []
    for f in mesh.faces:
        face = tuple(v.index for v in f.verts)
        outward = f.normal.dot(f.calc_center_median() - centre) > 0
        faces.append(face if outward else face[::-1])
    mesh.free()
    return out, faces


# ---------------------------------------------------------------------------
# Creature description
# ---------------------------------------------------------------------------


@dataclass
class Creature:
    """Customise a tree’s shape, colours and pose before scaling it for the scene.

    A default tree is about four Blender units tall. Its roots sit at height 0.
    `crown` lists colours for the cubes that form the treetop. Repeat a colour
    to use it more often. Change `seed` to vary cube placement and bark colours.
    """

    name: str
    crown: list
    seed: int
    # `base` is the trunk’s half-width at ground level. Give `chin` and `brow`
    # as (half-width, height) to shape the bottom and top of the face.
    # Use at least one row of triangles below the face (`belly_rows`).
    # `neck` extends the trunk above the brow. `neck_width` scales the brow width.
    base: float = 1.16
    chin: tuple = (0.90, 1.32)
    brow: tuple = (0.70, 2.18)
    belly_rows: int = 2
    neck: float = 1.0
    neck_width: float = 0.86
    # `crown_height` places the treetop’s centre above the ground.
    # For `crown_size`, halve the desired width, depth and height, in that order.
    # Smaller `cube` values give the treetop finer detail.
    crown_height: float = 3.25
    crown_size: tuple = (1.55, 1.15, 0.95)
    cube: float = 0.50
    # Set `stagger` to 0 to align columns or `raggedness` to 0 for a smoother edge.
    stagger: float = 0.9
    raggedness: float = 0.16
    # Raise `fringe` to reveal more of the face. Increase `droop` to lower the sides.
    droop: float = 0.60
    fringe: float = 2.20
    # Place flowers relative to the centre. (1, 0) is the right edge, (0, 1) the top.
    flowers: list = field(default_factory=list)
    flower_size: float = 0.30
    # `smile_eyes` draws closed eyes. `eye_scale` sizes open eyes only.
    # `line` sets the stroke radius. `dots` multiplies it to size the corner dots.
    smile_eyes: bool = False
    face_scale: float = 1.12
    eye_scale: float = 1.18
    line: float = 0.028
    dots: float = 2.4
    # `dancing` replaces roots with feet. Increase the two `arms` values to
    # raise the left and right hands. Turn off `boughs` to hide the upper branches.
    dancing: bool = False
    arms: tuple = (1.0, 1.0)
    arm_width: float = 1.0
    arm_length: float = 1.0
    boughs: bool = True


# ---------------------------------------------------------------------------
# Trunk
# ---------------------------------------------------------------------------

DEPTH = 0.80


def around(angle_degrees, radius, height):
    """Locate a point around the trunk in degrees. Start at the front and turn right."""
    a = math.radians(angle_degrees)
    return Vector((radius * math.sin(a), -radius * DEPTH * math.cos(a), height))


def build_trunk(sketch, spec, rng):
    """Build the trunk and return the position and tilt for drawing the face."""
    browns = [rgb(c) for c in BROWNS]
    chin_r, chin_z = spec.chin
    brow_r, brow_z = spec.brow
    even = [0, 58, 110, 150, 180, 210, 250, 302]
    odd = [30, 90, 135, 165, 195, 225, 270, 330]

    # Offset alternate rows to give the bark a zigzag pattern.
    rows = []
    count = spec.belly_rows
    for i in range(count):
        t = i / count
        radius = chin_r + (spec.base - chin_r) * (1 - t) ** 1.2
        turned = (count - i) % 2 == 1
        wobble = 0.05 if i else 0.0
        lift = 0.0 if i or spec.dancing else 0.16
        rows.append(
            [
                around(
                    a + rng.uniform(-60, 60) * wobble,
                    radius,
                    chin_z * t + lift + rng.uniform(-1, 1) * wobble,
                )
                for a in (odd if turned else even)
            ]
        )

    # Align the chin corners with the brow so the face lies flat.
    chin_angles = [0, 64, 120, 150, 180, 210, 240, 296]
    brow_angles = [44, 100, 140, 170, 190, 220, 260, 316]
    chin = [around(a, chin_r, chin_z) for a in chin_angles]
    brow = [around(a, brow_r, brow_z) for a in brow_angles]
    chin[0].z -= 0.13
    slope = (brow[0].y - chin[0].y) / (brow[0].z - chin[0].z)
    for corner in (chin[1], chin[7]):
        corner.y = chin[0].y + slope * (corner.z - chin[0].z)
    rows += [chin, brow]

    # Extend the trunk into the treetop.
    top_r = brow_r * spec.neck_width
    rows.append([around(a, top_r, brow_z + spec.neck / 2) for a in even])
    rows.append([around(a, top_r, brow_z + spec.neck) for a in odd])

    # Keep eight points in each row so the triangles line up.
    points = [p for row in rows for p in row]
    faces, colours = [], []
    starts_turned = count % 2 == 1
    bottom = []
    for r in range(len(rows) - 1):
        low, high = r * 8, (r + 1) * 8
        lower_turned = (r % 2 == 1) != starts_turned
        for i in range(8):
            j = (i + 1) % 8
            if lower_turned:
                up, down = (low + i, low + j, high + j), (low + i, high + j, high + i)
            else:
                up, down = (low + i, low + j, high + i), (low + j, high + j, high + i)
            if r == 0 and not spec.dancing:
                bottom.append(up)
                faces.append(down)
                colours.append(rng.choice(browns[:4]))
                continue
            for face in (up, down):
                if r == count and is_face_patch(face, low, high):
                    continue
                # Vary the bark colour to distinguish adjacent triangles.
                pool = browns[1::2] if face is up else browns[0::2]
                faces.append(face)
                colours.append(rng.choice(pool))

    top = (len(rows) - 1) * 8
    faces.append(tuple(range(top, top + 8)))
    colours.append(rgb(BARK))

    # Give the facial features a single background without triangle lines.
    low, high = count * 8, (count + 1) * 8
    patch = (low + 7, low, low + 1, high, high + 7)
    faces.append(patch)
    colours.append(rgb(FACE))

    # Add roots at the front and sides. Rear roots would peek out behind the trunk.
    for left, right, top in bottom:
        a, b, c = points[left], points[right], points[top]
        middle = (a + b) / 2
        outward = Vector((middle.x, middle.y, 0)).normalized()
        if outward.y > 0.35:
            faces.append((left, right, top))
            colours.append(rng.choice(browns))
            continue
        ridge = middle.lerp(c, 0.52)
        reach = 0.56 + rng.uniform(-0.06, 0.10)
        tip = middle + outward * reach
        tip.z = 0
        ridge += outward * 0.10
        base = len(points)
        points += [ridge, tip]
        for face, pool in (
            ((left, base, top), browns[0::2]),
            ((base, right, top), browns[1::2]),
            ((left, base + 1, base), browns[0:2]),
            ((base + 1, right, base), browns[3:5]),
        ):
            faces.append(face)
            colours.append(rng.choice(pool))

    if spec.dancing:
        faces.append(tuple(range(7, -1, -1)))
        colours.append(rgb(BARK))

    sketch.solid(points, faces, colours, contrast=0.55, outline=1.25, creases=0.8)

    # Mark the front corners with dots, stopping at the brow.
    for p in points[: (count + 2) * 8]:
        if p.y < 0.05:
            sketch.dot(p, spec.dots)

    # Align the eyes and mouth with the slope of the face.
    corners = [Vector(points[i]) for i in patch]
    normal = polygon_normal(corners)
    right = Vector((1, 0, 0))
    up = normal.cross(right).normalized()
    centre = (corners[1] + (corners[3] + corners[4]) / 2) / 2
    frame = Matrix.Identity(4)
    for column, axis in enumerate((right, up, normal, centre)):
        for row in range(3):
            frame[row][column] = axis[row]
    return frame


def is_face_patch(face, low, high):
    """Identify bark triangles to leave out so the face shows through."""
    return set(face) <= {low + 7, low, low + 1, high, high + 7}


# ---------------------------------------------------------------------------
# Face
# ---------------------------------------------------------------------------


def plate(sketch, frame, outline, height, colour, line=0.0, sink=0.02):
    """Add a raised detail such as an eye to the surface located by `frame`.

    List the `(x, y)` points in `outline` anticlockwise. `height` sets how far
    the detail protrudes and `sink` extends it into the surface. Set `line`
    to 1 for the usual border thickness or 0 for no border.
    """
    n = len(outline)
    points = [frame @ Vector((x, y, -sink)) for x, y in outline]
    points += [frame @ Vector((x, y, height)) for x, y in outline]
    faces = [tuple(range(n, 2 * n))]
    faces += [(i, (i + 1) % n, (i + 1) % n + n, i + n) for i in range(n)]
    sketch.solid(points, faces, rgb(colour), contrast=0.0, outline=0.0)
    if line:
        sketch.stroke(points[n:] + [points[n]], line)


def ellipse(cx, cy, rx, ry, steps=32):
    return [
        (cx + rx * math.cos(2 * math.pi * i / steps), cy + ry * math.sin(2 * math.pi * i / steps))
        for i in range(steps)
    ]


def build_face(sketch, spec, frame):
    """Draw the expression. `face_scale` resizes all features together."""
    s = spec.face_scale
    e = s * spec.eye_scale
    eye_x, eye_y = 0.30 * s, 0.10 * s

    for side in (-1, 1):
        # Draw each closed eye as a curve and each open eye as an oval with a glint.
        if spec.smile_eyes:
            arch = [
                frame
                @ Vector(
                    (
                        side * eye_x + 0.115 * s * math.cos(t),
                        eye_y - 0.05 * s + 0.12 * s * math.sin(t),
                        0.03,
                    )
                )
                for t in (math.pi * (0.04 + 0.92 * i / 14) for i in range(15))
            ]
            sketch.stroke(arch, 1.35 * s, EYE)
        else:
            plate(sketch, frame, ellipse(side * eye_x, eye_y, 0.092 * e, 0.112 * e), 0.03, EYE)
            plate(
                sketch,
                frame,
                ellipse(side * eye_x - 0.028 * e, eye_y + 0.042 * e, 0.033 * e, 0.036 * e),
                0.04,
                "#ffffff",
            )
        plate(
            sketch, frame, ellipse(side * 0.475 * s, eye_y - 0.20 * s, 0.10 * s, 0.066 * s), 0.012, CHEEK
        )

    # Increase `w` for a wider smile or `drop` for a deeper one.
    w, drop, y = 0.155 * s, 0.185 * s, eye_y - 0.105 * s
    lower = [(w * math.cos(t), y - drop * math.sin(t)) for t in arc_steps(0, math.pi, 20)]
    upper = [(-w + 2 * w * i / 8, y - 0.03 * s * math.sin(math.pi * i / 8)) for i in range(1, 8)]
    mouth = (lower + upper)[::-1]
    plate(sketch, frame, mouth, 0.02, MOUTH, line=1.0)
    tongue = [
        (0.095 * s * math.cos(t), y - 0.135 * s + 0.058 * s * math.sin(t))
        for t in arc_steps(0, math.pi, 12)
    ]
    chin_curve = [
        (0.095 * s * math.cos(t), y - 0.135 * s - 0.036 * s * math.sin(t))
        for t in arc_steps(math.pi, 0, 12)
    ]
    plate(sketch, frame, tongue + chin_curve[1:-1], 0.028, TONGUE)


def arc_steps(start, end, count):
    return [start + (end - start) * i / count for i in range(count + 1)]


# ---------------------------------------------------------------------------
# Limbs, leaves and feet
# ---------------------------------------------------------------------------


def limb(sketch, path, radii, colour=BARK, sides=6):
    """Draw a branch with one radius per path point. Smaller radii taper the tip.

    Keep the path mostly horizontal or upright. A segment running straight
    front to back can collapse to a line.
    """
    path = [Vector(p) for p in path]
    points, faces = [], []
    for i, p in enumerate(path):
        before, after = path[max(i - 1, 0)], path[min(i + 1, len(path) - 1)]
        direction = (after - before).normalized()
        across = direction.cross(Vector((0, 1, 0))).normalized()
        depth = across.cross(direction)
        for k in range(sides):
            t = 2 * math.pi * (k + 0.5) / sides
            points.append(p + (across * math.cos(t) + depth * math.sin(t)) * radii[i])
    for i in range(len(path) - 1):
        for k in range(sides):
            m = (k + 1) % sides
            low, high = i * sides, (i + 1) * sides
            faces.append((low + k, high + k, high + m, low + m))
    end = (len(path) - 1) * sides
    faces.append(tuple(range(sides)))
    faces.append(tuple(end + k for k in reversed(range(sides))))

    # Check that the branch surfaces face outwards for shading.
    first = polygon_normal([points[i] for i in faces[0]])
    if first.dot(points[0] - path[1]) < 0:
        faces = [f[::-1] for f in faces]
    sketch.solid(points, faces, rgb(colour), contrast=0.8, outline=1.1)


def leaf(sketch, root, angle, length, width):
    """Grow a leaf from `root`. Measure `angle` in radians from right towards up."""
    along = Vector((math.cos(angle), 0, math.sin(angle)))
    across = Vector((-math.sin(angle), 0, math.cos(angle)))
    front = Vector((0, -1, 0))
    root = Vector(root) + front * 0.03
    steps = 10
    spine, left, right = [], [], []
    for i in range(steps + 1):
        t = i / steps
        half = width * math.sin(math.pi * t**0.85) ** 0.8 if 0 < i < steps else 0.0
        centre = root + along * length * t
        spine.append(centre + front * (0.05 * math.sin(math.pi * t) + 0.02))
        left.append(centre + across * half)
        right.append(centre - across * half)

    # Shade one side more darkly to emphasize the raised centre vein.
    points = spine + left + right
    n = steps + 1
    faces, colours = [], []
    light, dark = rgb(LEAF), rgb(LEAF) * 0.72
    for i in range(steps):
        for face, colour in (
            ((i, n + i, n + i + 1, i + 1), light),
            ((i, i + 1, 2 * n + i + 1, 2 * n + i), dark),
        ):
            normal = polygon_normal([points[k] for k in face])
            faces.append(face if normal.dot(front) > 0 else face[::-1])
            colours.append(colour)
    sketch.solid(points, faces, colours, contrast=0.3, outline=1.0)


def build_arm(sketch, spec, side, lift):
    """Increase `lift` to raise the arm. Set `side` to -1 for left or 1 for right."""
    w, long = spec.arm_width, spec.arm_length
    z = spec.chin[1] + 0.02
    start = Vector((side * spec.chin[0] * 0.80, -0.05, z - 0.12))
    elbow = start + Vector((side * (0.12 + 0.30 * long), -0.25, 0.26 * lift * long))
    hand = elbow + Vector((side * 0.30 * long, -0.75, 0.50 * lift * long))
    limb(sketch, [start, elbow, hand], [0.115 * w, 0.085 * w, 0.055 * w])

    # Put one leaf on a side twig and two on the hand.
    fork = elbow.lerp(hand, 0.45) + Vector((0, 0.08, 0))
    twig = fork + Vector((side * 0.24 * long, 0, 0.10 * long))
    limb(sketch, [fork, twig], [0.05 * w, 0.04 * w])
    outward = 0 if side > 0 else math.pi
    size = 0.36 * (0.6 + 0.4 * w)
    leaf(sketch, twig, outward + side * math.radians(12), size, size * 0.30)
    leaf(sketch, hand, outward + side * math.radians(48), size * 1.1, size * 0.32)
    leaf(sketch, hand, outward + side * math.radians(112), size, size * 0.30)


def build_boughs(sketch, spec):
    """Extend two thick branches from brow height into the treetop."""
    r, z = spec.brow
    for side in (-1, 1):
        a = Vector((side * r * 0.55, 0.05, z + 0.02))
        b = Vector((side * r * 1.05, 0.05, z + 0.45))
        c = Vector((side * r * 1.45, 0.05, z + 0.85))
        limb(sketch, [a, b, c], [0.26, 0.19, 0.15])


def build_dancing_legs(sketch, rng):
    """Plant the right foot and kick the left foot outwards."""
    browns = [rgb(c) for c in BROWNS]

    def foot(ankle, toe, width, height):
        """Shape a pointed foot with the toe aimed away from the ankle."""
        ankle, toe = Vector(ankle), Vector(toe)
        forward = (toe - ankle).normalized()
        across = Vector((0, 1, 0)).cross(forward)
        up = across if across.z > 0 else -across
        depth = Vector((0, 1, 0))
        heel = ankle - forward * width
        corners = [toe]
        for d in (-1, 1):
            corners += [
                heel + depth * width * d,
                ankle + forward * width * 1.1 + depth * width * 1.1 * d,
                heel + up * height + depth * width * 0.8 * d,
                ankle + forward * width * 0.7 + up * height + depth * width * 0.7 * d,
            ]
        points, faces = convex_hull(corners)
        colours = [rng.choice(browns[:4]) for _ in faces]
        sketch.solid(points, faces, colours, contrast=0.8, outline=1.1, creases=0.7)

    limb(sketch, [(0.32, -0.3, 0.35), (0.35, -0.42, -0.58)], [0.33, 0.24], BROWNS[1])
    foot((0.36, -0.45, -0.66), (1.05, -0.70, -0.62), 0.29, 0.34)
    limb(sketch, [(-0.42, -0.1, 0.12), (-1.02, -0.25, -0.30)], [0.30, 0.24], BROWNS[1])
    foot((-1.16, -0.30, -0.38), (-1.72, -0.40, 0.26), 0.27, 0.32)


# ---------------------------------------------------------------------------
# Crown
# ---------------------------------------------------------------------------


def pack_crown(spec, rng, turn):
    """Arrange cubes in a rounded treetop with narrow gaps between cubes.

    Each result pairs a cube’s centre with its distance from the middle,
    scaled so that 1 marks the outer surface.
    """
    rx, ry, rz = spec.crown_size
    step = spec.cube * 1.04
    reach = math.ceil(max(spec.crown_size) / step) + 2
    grid = range(-reach, reach + 1)
    chosen = []
    for i in grid:
        for j in grid:
            # Slide each column as a unit to preserve the gaps between cubes.
            slide = rng.uniform(-0.5, 0.5) * spec.stagger
            for k in grid:
                offset = turn @ (Vector((i + 0.5, j + 0.5, k + slide)) * step)
                depth = math.hypot(offset.x / rx, offset.y / ry, offset.z / rz)
                if depth > 1.0 + rng.uniform(-0.5, 0.5) * spec.raggedness:
                    continue

                # Trim the lower edge as seen by the camera so the eyes stay visible.
                p = offset + Vector((0, 0, spec.crown_height))
                lowest = spec.fringe - spec.droop * min(1.0, abs(p.x) / rx) ** 2
                if p.dot(SCREEN_UP) - spec.cube * 0.7 < lowest:
                    continue
                chosen.append((p, depth))
    return chosen


def add_cube(sketch, centre, size, turn, colour):
    """Draw a cube with edge length `size`. `turn` sets its orientation."""
    half = size / 2
    corners = [Vector((x, y, z)) * half for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    points = [centre + turn @ c for c in corners]
    sketch.solid(points, faces, colour, contrast=1.0, outline=1.25, creases=0.6)


def build_crown(sketch, spec, rng):
    """Build the treetop from coloured cubes and decorate it with flowers."""
    turn = (Matrix.Rotation(math.radians(13), 3, "X") @ Matrix.Rotation(math.radians(34), 3, "Z"))
    cubes = pack_crown(spec, rng, turn)
    palette = [rgb(c) for c in spec.crown]
    for centre, depth in cubes:
        # Darken the underside to make the treetop look round.
        height = (centre.z - spec.crown_height) / spec.crown_size[2]
        tone = max(0.55, min(1.0, 0.92 + 0.35 * height))
        colour = rng.choice(palette) * tone
        add_cube(sketch, centre, spec.cube, turn, colour)

    # Bring each flower forward until it clears the cubes behind it.
    for x, y in spec.flowers:
        x *= spec.crown_size[0]
        y = y * spec.crown_size[2]
        centre = Vector((0, 0, spec.crown_height)) + Vector((x, 0, 0)) + SCREEN_UP * y
        nearest = 0.0
        for p, _ in cubes:
            offset = p - centre
            apart = max(abs(offset.x), abs(offset.dot(SCREEN_UP)))
            if apart < spec.cube * 0.8 + spec.flower_size:
                nearest = min(nearest, offset.dot(VIEW) - spec.cube * 0.95)
        build_flower(sketch, centre + VIEW * nearest, spec.flower_size, rng.uniform(-12, 12))


def build_flower(sketch, centre, size, spin):
    """Draw five petals facing the viewer. `spin` rotates the flower in degrees."""
    frame = Matrix.Identity(4)
    for column, axis in enumerate((Vector((1, 0, 0)), SCREEN_UP, -VIEW, centre)):
        for row in range(3):
            frame[row][column] = axis[row]

    # `petal` sets each petal’s radius and `reach` sets its distance from the centre.
    petal, reach = size * 0.43, size * 0.60
    outline = []
    for i in range(80):
        t = 2 * math.pi * i / 80
        sector = 2 * math.pi / 5
        off = (t + sector / 2) % sector - sector / 2
        r = reach * math.cos(off) + math.sqrt(max(0, petal**2 - (reach * math.sin(off)) ** 2))
        turn = t + math.pi / 2 + math.radians(spin)
        outline.append((r * math.cos(turn), r * math.sin(turn)))
    plate(sketch, frame, outline, 0.06, PETAL, line=1.1)
    plate(sketch, frame, ellipse(0, 0, size * 0.25, size * 0.25), 0.09, POLLEN, line=0.6)


# ---------------------------------------------------------------------------
# Scene
# ---------------------------------------------------------------------------


def build_creature(spec, position, size, tilt=0.0):
    """Place a tree at `(x, y, z)`. Positive values move it right, back and up.

    `size` scales the whole tree. Set `tilt` in degrees to lean right (positive) or left (negative).
    """
    rng = random.Random(spec.seed)
    place = (
        Matrix.Translation(position)
        @ Matrix.Rotation(math.radians(tilt), 4, "Y")
        @ Matrix.Scale(size, 4)
    )
    sketch = Sketch(spec.name, place, spec.line)
    if spec.boughs:
        build_boughs(sketch, spec)
    for side, lift in zip((-1, 1), spec.arms):
        build_arm(sketch, spec, side, lift)
    if spec.dancing:
        build_dancing_legs(sketch, rng)
    frame = build_trunk(sketch, spec, rng)
    build_face(sketch, spec, frame)
    # Keep the cube pattern stable when the trunk changes.
    build_crown(sketch, spec, random.Random(f"crown {spec.seed}"))
    return sketch


def make_material(name, shaded):
    """Use the painted colours. Enable `shaded` for soft shadows where parts meet."""
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    nodes, links = material.node_tree.nodes, material.node_tree.links
    nodes.clear()
    output = nodes.new("ShaderNodeOutputMaterial")
    emission = nodes.new("ShaderNodeEmission")
    colour = nodes.new("ShaderNodeVertexColor")
    colour.layer_name = "Colour"
    links.new(emission.outputs[0], output.inputs[0])
    if not shaded:
        links.new(colour.outputs[0], emission.inputs[0])
        return material

    # Tint the shadows warm brown.
    occlusion = nodes.new("ShaderNodeAmbientOcclusion")
    occlusion.only_local = True
    occlusion.samples = 3
    occlusion.inputs["Distance"].default_value = 0.7
    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.1
    ramp.color_ramp.elements[0].color = (0.42, 0.26, 0.26, 1)
    ramp.color_ramp.elements[1].position = 0.75
    ramp.color_ramp.elements[1].color = (1, 1, 1, 1)
    multiply = nodes.new("ShaderNodeMix")
    multiply.data_type = "RGBA"
    multiply.blend_type = "MULTIPLY"
    multiply.inputs["Factor"].default_value = 1.0
    links.new(occlusion.outputs["AO"], ramp.inputs[0])
    links.new(colour.outputs[0], multiply.inputs["A"])
    links.new(ramp.outputs[0], multiply.inputs["B"])
    links.new(multiply.outputs["Result"], emission.inputs[0])
    return material


def add_object(scene, name, geometry, material):
    points, faces, colours = geometry
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(points, [], faces)
    attribute = mesh.color_attributes.new("Colour", "FLOAT_COLOR", "CORNER")
    values = []
    for polygon, colour in zip(mesh.polygons, colours):
        values.extend((*colour, 1.0) * polygon.loop_total)
    attribute.data.foreach_set("color", values)
    mesh.materials.append(material)
    scene.collection.objects.link(bpy.data.objects.new(name, mesh))


def make_scene(name, sketches, materials, width, square, margin):
    """Fit the camera to the artwork at the requested pixel width before scaling.

    The height follows the artwork unless `square` is true. A `margin` of 0.02
    adds 2% of the longer dimension on each side.
    """
    scene = bpy.data.scenes.new(name)
    for sketch in sketches:
        add_object(scene, f"{sketch.name} body", sketch.fill, materials[0])
        add_object(scene, f"{sketch.name} lines", sketch.ink, materials[1])

    # Include the outlines when measuring the artwork to avoid clipping them.
    points = [p for s in sketches for p in s.fill[0] + s.ink[0]]
    xs, ys = [p.x for p in points], [p.dot(SCREEN_UP) for p in points]
    wide, tall = max(xs) - min(xs), max(ys) - min(ys)
    border = margin * max(wide, tall)
    wide, tall = wide + 2 * border, tall + 2 * border
    if square:
        wide = tall = max(wide, tall)

    # Keep distant objects the same apparent size as nearby ones.
    data = bpy.data.cameras.new(name)
    data.type = "ORTHO"
    data.ortho_scale = max(wide, tall)
    data.clip_end = 200
    camera = bpy.data.objects.new(f"{name} camera", data)
    middle = Vector(((max(xs) + min(xs)) / 2, 0, 0)) + SCREEN_UP * (max(ys) + min(ys)) / 2
    camera.location = middle - VIEW * 50
    camera.rotation_euler = (math.pi / 2 - ELEVATION, 0, 0)
    scene.collection.objects.link(camera)
    scene.camera = camera
    scene.render.resolution_x = width
    scene.render.resolution_y = round(width * tall / wide)
    return scene


def set_render(scene, samples, scale):
    """Prepare a transparent PNG render. More samples reduce grain but take longer."""
    scene.world = bpy.data.worlds.new(f"{scene.name} world")
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = False
    scene.cycles.seed = 1
    scene.cycles.max_bounces = 0
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 6
    scene.render.film_transparent = True
    scene.render.resolution_percentage = round(100 * scale)
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"
    scene.render.image_settings.compression = 100


def logo_sketches():
    orange = Creature(
        "Orange",
        ORANGE_CROWN,
        seed=7,
        smile_eyes=True,
        crown_height=2.95,
        crown_size=(1.60, 1.25, 1.30),
        cube=0.46,
        raggedness=0.34,
        droop=0.25,
        flowers=[(-0.42, 0.0), (0.52, 0.22)],
        arms=(1.2, 1.1),
        arm_length=0.9,
    )
    green = Creature(
        "Green",
        GREEN_CROWN,
        seed=6,
        crown_height=2.95,
        crown_size=(1.80, 1.30, 1.40),
        cube=0.48,
        raggedness=0.34,
        droop=0.45,
        flowers=[(-0.35, 0.40), (0.30, 0.05), (0.66, 0.32)],
    )
    pink = Creature(
        "Pink",
        PINK_CROWN,
        seed=1,
        dancing=True,
        crown_size=(1.50, 1.20, 1.15),
        cube=0.52,
        droop=0.50,
        line=0.034,
        flowers=[(-0.35, 0.10), (0.42, 0.45)],
        flower_size=0.36,
        arms=(0.95, 1.25),
    )
    return [
        build_creature(orange, (-3.42, 0.0, 0), 0.92, tilt=-3),
        build_creature(green, (0, 0.4, 0), 1.12),
        build_creature(pink, (3.25, -0.4, 0.42), 0.76, tilt=5),
    ]


def icon_sketches():
    icon = Creature(
        "Icon",
        GREEN_CROWN,
        seed=10,
        base=1.30,
        chin=(1.25, 0.75),
        brow=(1.12, 2.00),
        belly_rows=1,
        neck=0.40,
        neck_width=0.55,
        crown_height=2.22,
        crown_size=(1.75, 1.40, 1.30),
        cube=0.86,
        stagger=0.7,
        fringe=1.62,
        droop=0.35,
        face_scale=1.8,
        eye_scale=1.25,
        line=0.060,
        dots=1.6,
        flowers=[(0.56, 0.42)],
        flower_size=0.48,
        arms=(1.6, 1.6),
        arm_width=1.7,
        arm_length=0.70,
        boughs=False,
    )
    return [build_creature(icon, (0, 0, 0), 1.0)]


def parse_arguments():
    parser = argparse.ArgumentParser(prog="build_logo.py")
    parser.add_argument("--only", choices=["logo", "icon"])
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--blend", action="store_true")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    own = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    return parser.parse_args(own)


def main():
    options = parse_arguments()
    options.out.mkdir(parents=True, exist_ok=True)

    # `--only` limits PNG output. Both scenes remain available in `logo.blend`.
    bpy.ops.wm.read_factory_settings(use_empty=True)
    empty = bpy.context.scene
    materials = (make_material("Body", True), make_material("Lines", False))
    scenes = {
        "logo": make_scene("logo", logo_sketches(), materials, 2000, False, 0.012),
        "icon": make_scene("icon", icon_sketches(), materials, 1024, True, 0.02),
    }
    for scene in scenes.values():
        set_render(scene, options.samples, options.scale)
    bpy.context.window.scene = scenes["logo"]
    bpy.data.scenes.remove(empty)

    # Saving replaces any existing `logo.blend` without a backup.
    if options.blend:
        bpy.context.preferences.filepaths.save_version = 0
        bpy.ops.wm.save_as_mainfile(filepath=str(options.out / "logo.blend"), compress=True)
    for name, scene in scenes.items():
        if options.only in (None, name):
            scene.render.filepath = str(options.out / f"{name}.png")
            bpy.ops.render.render(write_still=True, scene=name)


if __name__ == "__main__":
    main()
