# Stage 0 reference trees

Use the linden to test overlapping broad leaves and the pine to test gaps
between needles and between shoots. Both trees use explicit geometry.
The [card fixtures](stage4.md#the-card-result-changes-the-bake) exercise the same baking contract.

| Model | Individual geometry | Top above origin | Foliage triangles in the scene |
| --- | --- | ---: | ---: |
| Small-leaved linden (*Tilia cordata*), `TICO5.glb` | 17,510 leaves × 15 triangles | 20.70 m | 262,650 |
| Scots pine (*Pinus sylvestris*), `PISY5.glb` | 2,499 shoots × 190 needles = 474,810 needles | 15.53 m | 125,349,840 |

Load scene 0 of each file in `assets/local/rami/`. In Bevy the asset paths
are `local/rami/TICO5.glb#Scene0` and `local/rami/PISY5.glb#Scene0`.
Coordinates are in metres. The root rotates the source from Z up to Y up.
The files each contain one tree at its own origin, without stand placements.

**Filter by material for the canopy test.** Both materials are opaque and
double-sided. `Foliage` contains only leaf blades or needles. `Wood` includes
the trunk, branches, leaf stalks and shoot twigs. The pine shares one shoot
mesh with a primitive for each material across all placements. Traverse the
scene hierarchy and compose the node transforms. Loading just the unique
meshes would give the pine a single shoot. Keep the instances when building
a ray tracer to avoid expanding 125 million triangles.

The colours and roughness are placeholders. Use the same flat colours on
the geometry and voxel paths for visibility comparisons. These assets give
us no measured RGB shading reference.

## Source and reuse

The European Commission Joint Research Centre publishes the Järvselja
summer stands for the Radiation Transfer Model Intercomparison (RAMI-V).

- The [birch stand](https://rami-benchmark.jrc.ec.europa.eu/_www/phase/phase_exp.php?strNext=filter_testcases&strPhase=RAMI5&strTag=level3&strTagValue=ACT_HET09_JBS_SUM) contains several species. We use
  linden `TICO5`, its [leaf definition](https://rami-benchmark.jrc.ec.europa.eu/_www/RAMI5/images/HET09_JBS_SUM/TICO_leaf.def)
  and the wood and foliage files in the [birch archive].
- The [pine stand](https://rami-benchmark.jrc.ec.europa.eu/_www/phase/phase_exp.php?strNext=filter_testcases&strPhase=RAMI5&strTag=level3&strTagValue=ACT_HET07_JPS_SUM) supplies
  `PISY5`, its [shoot definition](https://rami-benchmark.jrc.ec.europa.eu/_www/RAMI5/images/HET07_JPS_SUM/PISY_shoot.def)
  and the stem, branch and foliage files in the [pine archive].

The [Commission reuse notice](https://commission.europa.eu/legal-notice_en)
sets CC BY 4.0 as the default for EU-owned content, subject to exceptions
and third-party rights. Neither archive includes a model-specific licence.
Keep the downloads and derived models local until redistribution rights
are clear. Credit the JRC and identify the conversion if sharing is cleared.

[birch archive]: https://rami-benchmark.jrc.ec.europa.eu/_www/RAMI5/images/HET09_JBS_SUM/jarvselja_birchstand_architecture.zip

[pine archive]: https://rami-benchmark.jrc.ec.europa.eu/_www/RAMI5/images/HET07_JPS_SUM/jarvselja_pinestand_architecture.zip

## Rebuild the pair

Download the [birch archive] and [pine archive]. Save both ZIPs in
`assets/local/rami/` under their original names. Leave them zipped.

From the project root, run the converter with Python 3, NumPy and SciPy.
It checks both downloads and writes the two tree models beside the ZIPs.

```sh
python3 tools/prepare_rami.py
```

The linden keeps the original triangles. The pine source defines needles as
elongated spheres, 28.5 mm long and 0.92 mm wide before the shoot transform.
The converter tessellates each into a closed mesh with 12 longitude and
12 latitude intervals. It preserves shear by splitting each shoot transform
across two glTF nodes. Twigs and leaf stalks get rounded ends.

### How much does needle tessellation matter?

The default shoot has 2.3% less needle surface area than the analytic
ellipsoids before placement. The check below measures coverage in one pine patch with
wood hidden. The orthographic camera looks along −Z at a 1.5 × 1.0 m
rectangle centred at X = 0.17 m and Y = 13.9 m in the Y-up scene. The
sky fraction counts unoccluded pixel centres on a regular grid.

| Intervals around and along each needle | Sky at 3,000 × 2,000 | Sky at 6,000 × 4,000 |
| --- | ---: | ---: |
| 12 (default) | 46.862% | 46.865% |
| 24 | 46.524% | 46.527% |

Finer needles reduced visible sky by 0.34 percentage points on this patch.
Doubling the image resolution changed either result by less than 0.004
points. This single view gives no bound for the rest of the tree. Use
the **same GLB for reference and bake**. To check sensitivity, run
`python3 tools/prepare_rami.py --needle-sides 24` for `PISY5-24.glb`.
Keep the original ellipsoids available for a higher-accuracy reference.

## Checks

- Parsed both GLBs with Rust `gltf` 1.4.1. Composed the node transforms,
  checked index bounds and material assignments, and counted the triangles
  above. Verified that the linden has 92.0224 m² of one-sided leaf area.
- Checked the source matrix convention against the published five-degree
  orientation bins for [linden](https://rami-benchmark.jrc.ec.europa.eu/_www/RAMI5/images/HET09_JBS_SUM/TICO5_folzenithist.dat)
  and [pine](https://rami-benchmark.jrc.ec.europa.eu/_www/RAMI5/images/HET07_JPS_SUM/PISY5_folzenithist.dat).
  Each bin agrees to the published four decimal places. The pine check
  concerns shoot orientation, separate from the individual needle normals.
- Inspected orthographic views of both trees, 1.5 m crown patches and
  individual foliage elements. The [reference renderer](reference.md#tree-checks)
  compares each tree against an independently rasterized visibility mask.

### SHA-256

Source hashes identify the exact downloads. Output hashes record this run
with NumPy 2.4.6 and SciPy 1.17.1. Floating-point differences between
platforms may change generated bytes.

```text
b9ed90ba22c1ccfe414b37cb6861c1166dde115a8eabb52e02f3b07a8bf8fa79  jarvselja_birchstand_architecture.zip
5db88dd2600b935878e84ca6ebc0043b754349650139fe60edfe89cfcadd9194  jarvselja_pinestand_architecture.zip
9eb15bc564b35faaf592c29a334a9a3637b1f087786b0da35e0ead93c277b9e3  TICO5.glb
a5b89285bed7003c36007d5dab31ece52e0ac5bfee1be7172ff286e9e382ec0e  PISY5.glb
```
