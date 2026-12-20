"""Convert the two Järvselja reference trees to glTF 2.0. See docs/test-assets.md."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct
from zipfile import ZipFile

import numpy as np
from scipy.spatial.transform import Rotation


def rows(archive, name, prefix):
    """Read just the requested numeric records below the annotated Rayshade header."""
    with archive.open(name) as f:
        data = f.read().decode('latin1').split('End of Header', 1)[1]
    return [line.split()[1:] for line in data.splitlines() if line.startswith(prefix + ' ')]


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def triangles(records):
    p = np.asarray(records, dtype='<f4').reshape(-1, 3, 3)
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    keep = np.linalg.norm(n, axis=1) > 0
    points = p[keep].reshape(-1, 3)
    return points, unit(n[keep]).repeat(3, axis=0), np.arange(len(points)).reshape(-1, 3)


def capsule(radius, length, sides):
    """A cylinder with hemispherical ends, or a unit sphere for stretching into needles."""
    theta = np.arange(sides) * (2 * np.pi / sides)
    phi = np.linspace(-np.pi / 2, np.pi / 2, sides + 1)[1:-1]
    if length:
        phi = np.insert(phi, len(phi) // 2, 0.)
    x, y = np.outer(np.cos(phi), np.cos(theta)), np.outer(np.cos(phi), np.sin(theta))
    ring = np.stack((x, y, np.broadcast_to(np.sin(phi)[:, None], x.shape)), axis=-1)
    n = np.vstack(([0, 0, -1], ring.reshape(-1, 3), [0, 0, 1]))
    p = n * radius
    p[len(p) // 2:, 2] += length
    faces = []
    for i in range(sides):
        a, b = i + 1, (i + 1) % sides + 1
        faces.append((0, b, a))
        for _ in range(len(phi) - 1):
            faces.extend([(a, b, a + sides), (b, b + sides, a + sides)])
            a, b = a + sides, b + sides
        faces.append((a, b, len(p) - 1))
    return p, n, np.array(faces)


def repeat_mesh(mesh, matrices, offsets):
    p, n, indices = mesh
    vertices = p @ matrices + offsets[:, None, :]
    normals = unit(n @ np.linalg.inv(matrices).transpose(0, 2, 1))
    faces = indices + np.arange(len(offsets))[:, None, None] * len(p)
    # Reflections reverse winding when we bake the transform into the vertices.
    mirror = np.linalg.det(matrices) < 0
    faces[mirror] = faces[mirror, :, ::-1]
    return tuple(a.reshape(-1, 3) for a in (vertices, normals, faces))


def needles(records, sides):
    # Each sphere is centred at (0, 0, 1) before scaling and rotating about Y then Z.
    data = np.array(records)
    if data.shape != (190, 22) or not np.all(data[:, 0:4] == ['1', '0', '0', '1']):
        raise ValueError('Unexpected shoot definition')
    p, n, indices = capsule(1., 0., sides)
    rotation = Rotation.from_euler('yz', data[:, [12, 17]].astype(float), degrees=True)
    matrices = data[:, 5:8].astype(float)[:, :, None] * rotation.as_matrix().transpose(0, 2, 1)
    return repeat_mesh((p + [0., 0., 1.], n, indices), matrices, data[:, -3:].astype(float))


def material(name, rgb):
    return dict(name=name, doubleSided=True, alphaMode='OPAQUE',
                pbrMetallicRoughness=dict(baseColorFactor=[*rgb, 1.], metallicFactor=0.,
                                          roughnessFactor=0.85))


class Glb:
    def __init__(self, tree):
        self.binary = bytearray()
        self.children = []
        # The RAMI source uses Z up. Put the whole tree in glTF's Y-up frame.
        root = dict(name=tree, rotation=[-2**-0.5, 0., 0., 2**-0.5], children=self.children)
        self.doc = dict(asset=dict(version='2.0', generator='bevy_voxlets / JRC RAMI-V'),
                        scene=0, scenes=[dict(nodes=[0])], nodes=[root], meshes=[],
                        materials=[material('Wood', [0.22, 0.125, 0.065]),
                                   material('Foliage', [0.09, 0.30, 0.045])],
                        accessors=[], bufferViews=[])

    def add(self, key, entry):
        self.doc[key].append(entry)
        return len(self.doc[key]) - 1

    def accessor(self, data, indices=False):
        a = np.asarray(data, dtype='<u4' if indices else '<f4')
        if not np.isfinite(a).all():
            raise ValueError('Non-finite mesh data')
        view = self.add('bufferViews', dict(buffer=0, byteOffset=len(self.binary),
                                            byteLength=a.nbytes, target=34963 if indices else 34962))
        self.binary.extend(a.tobytes())
        if indices:
            return self.add('accessors', dict(bufferView=view, componentType=5125,
                                              type='SCALAR', count=a.size))
        return self.add('accessors', dict(bufferView=view, componentType=5126, type='VEC3',
                                          count=len(a), min=a.min(0).tolist(), max=a.max(0).tolist()))

    def primitive(self, mesh, material_id):
        p, n, indices = mesh
        return dict(attributes=dict(POSITION=self.accessor(p), NORMAL=self.accessor(n)),
                    indices=self.accessor(indices, True), material=material_id)

    def static_mesh(self, name, geometry, material_id):
        mesh = self.add('meshes', dict(name=name, primitives=[self.primitive(geometry, material_id)]))
        self.children.append(self.add('nodes', dict(name=name, mesh=mesh)))

    def shoots(self, foliage, twig, matrices, offsets):
        # RAMI has shear, so a single glTF TRS would lose information. Factor each
        # column-vector transform as rotation * signed scale * rotation, in two nodes.
        mesh = self.add('meshes', dict(name='Shoot', primitives=[self.primitive(foliage, 1),
                                                               self.primitive(twig, 0)]))
        left, scale, right = np.linalg.svd(matrices.transpose(0, 2, 1))
        # Move reflections onto the smallest scale axis so both rotations are proper.
        for rotation in (left, right.transpose(0, 2, 1)):
            mirror = np.linalg.det(rotation) < 0
            rotation[mirror, :, 2] *= -1
            scale[mirror, 2] *= -1
        np.testing.assert_allclose((left * scale[:, None, :]) @ right,
                                   matrices.transpose(0, 2, 1), atol=1e-10)
        outer = Rotation.from_matrix(left).as_quat()
        inner = Rotation.from_matrix(right).as_quat()
        for p, r, s, q in zip(offsets, outer, scale, inner):
            child = self.add('nodes', dict(mesh=mesh, rotation=q.tolist()))
            parent = dict(translation=p.tolist(), rotation=r.tolist(), scale=s.tolist(),
                          children=[child])
            self.children.append(self.add('nodes', parent))

    def write(self, path):
        self.doc['buffers'] = [dict(byteLength=len(self.binary))]
        meta = json.dumps(self.doc, separators=(',', ':'), allow_nan=False).encode()
        meta += b' ' * (-len(meta) % 4)
        with path.open('wb') as out:
            out.write(struct.pack('<4sII', b'glTF', 2, 28 + len(meta) + len(self.binary)))
            out.write(struct.pack('<I4s', len(meta), b'JSON'))
            out.write(meta)
            out.write(struct.pack('<I4s', len(self.binary), b'BIN\0'))
            out.write(self.binary)
        print(sha256(path.read_bytes()).hexdigest(), path)


def convert(directory, stand, digest, sides):
    src = directory / f'jarvselja_{stand}stand_architecture.zip'
    if sha256(src.read_bytes()).hexdigest() != digest:
        raise ValueError(f'Unexpected archive hash for {src}')
    pine = stand == 'pine'
    tree = 'PISY5' if pine else 'TICO5'
    prefix = src.stem + '/' if pine else ''
    definition = prefix + ('PISY_shoot.def' if pine else 'TICO_leaf.def')
    glb = Glb(tree)
    with ZipFile(src) as archive:
        parts = ['stem', 'branches'] if pine else ['wood']
        for part in parts:
            wood = rows(archive, f'{prefix}{tree}_{part}.dat', 'triangle')
            glb.static_mesh(part.title(), triangles(wood), 0)
        instances = rows(archive, f'{prefix}{tree}_foliage.dat', 'object')
        transforms = np.asarray([line[2:] for line in instances], dtype=float)
        matrices = transforms[:, :9].reshape(-1, 3, 3)
        offsets = transforms[:, 9:]
        count = 2499 if pine else 17510
        if transforms.shape != (count, 12):
            raise ValueError(f'Expected {count} transforms in {tree}')
        print(f'{tree}: {count} instances')
        cylinder, = rows(archive, definition, 'cylinder')
        twig = capsule(float(cylinder[0]), float(cylinder[-1]), 8)
        if pine:
            # First two spheres close the twig, the rest are the individual needles.
            shoot = needles(rows(archive, definition, 'sphere')[2:], sides)
            glb.shoots(shoot, twig, matrices, offsets)
        else:
            # This leaf is flat in the YZ plane, with a shared +X normal.
            points, _, _ = triangles(rows(archive, definition, 'triangle'))
            verts, indices = np.unique(points, axis=0, return_inverse=True)
            leaf = verts, np.tile([1., 0., 0.], (len(verts), 1)), indices.reshape(-1, 3)
            glb.static_mesh('Leaves', repeat_mesh(leaf, matrices, offsets), 1)
            glb.static_mesh('Petioles', repeat_mesh(twig, matrices, offsets), 0)
    suffix = f'-{sides}' if pine and sides != 12 else ''
    glb.write(directory / f'{tree}{suffix}.glb')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, nargs='?', default=Path('assets/local/rami'))
    parser.add_argument('--needle-sides', type=int, default=12, choices=(6, 8, 12, 16, 24))
    args = parser.parse_args()
    convert(args.directory, 'pine', '5db88dd2600b935878e84ca6ebc0043b754349650139fe60edfe89cfcadd9194',
            args.needle_sides)
    convert(args.directory, 'birch', 'b9ed90ba22c1ccfe414b37cb6861c1166dde115a8eabb52e02f3b07a8bf8fa79',
            args.needle_sides)
