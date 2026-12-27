# Rebuild one papyrus sheet from the raw X-ray frames, on an ordinary computer

You have traced a sheet in one of the published 9.4 um scroll scans, and the ink on it is faint or blurred. This tool goes back to the X-ray frames behind the scan and computes that sheet again, with the corrected camera geometry, straight into a stack of layers that the public ink readers take. It needs no graphics card and no rebuilt volume.

    bash install.sh              # clean Ubuntu 24.04: a C compiler, FFTW and a Python environment
    venv/bin/python rebuild_sheet.py --scroll PHerc1545 --mesh SHEET.tifxyz --out OUT --z 13000 13500

![the worked example](example/example.jpg)

*The worked example: 3.7 x 5.9 mm of a published sheet of PHerc0841, left as published, right rebuilt from the same frames.*

## Input and output

**In:** a scroll name (`PHerc1545` and `PHerc0841` are ready to use, `PHerc1203` too) and a mesh in the usual tifxyz format, in voxels of the scroll's published 9.4 um volume. `--x`, `--y` and `--z` take a part of it. The frames are read from the public bucket as they are needed; nothing is stored.

**Out:**

| file | what it is |
|---|---|
| `00.tif` to `20.tif` | the rebuilt layers, 8 bit, one voxel apart, in the grey scale of the published volume; `10.tif` lies on the mesh and, if the mesh is laid out the way the sheet is read, `00.tif` is the one nearest to the reader |
| `published/00.tif` to `20.tif` | the same points read from the published volume, to compare |
| `mask.tif` | 255 where the mesh covers the pixel; 0 outside and in holes that were bridged |
| `settings.json` | scroll, volume, filters, size, code version, quality figures, and the place on the mesh: `row0` and `col0` are the pixel of the whole mesh, at `pixels_per_node` pixels a node, where the stack begins |

Holes in a mesh are bridged by a smooth surface and rebuilt too, because ink readers change their picture within about a millimetre of a black gap; the mask says where. `--halves` also keeps the rebuild from the even and from the odd frames: what the two share is real, what differs is noise. Read `even_against_odd_views` in `settings.json` first. It should be about 0.97; a low value means the geometry or the mesh is wrong.

## The worked example

    bash example/run.sh

fetches the corner of a public mesh, rebuilds it, checks the result against the expected layer and draws `example/work/example.jpg`, which should look like the picture above.

## Time and memory

Measured on 4 ordinary processor cores with 15 GB of memory, reading the frames over the internet while it computes:

| piece | points | time | frames read |
|---|---|---|---|
| PHerc0841, 160 voxels high | 3.5 million | 5 min | 12 GB |
| the worked example | 5.4 million | 7 min | 23 GB |
| PHerc1203, 9 x 9 mm | 16 million | 16 min | 34 GB |

Time goes mostly with the height of the piece along the scroll, because every frame that sees it has to be read once, and then with the number of points. Memory stays between 1 and 3 GB. A piece may have at most 30 million points unless `--max_points` is raised.

## Why the published scans are blurred

The frames record the table that lifts the scroll as rising by a set amount each turn. Measured from the frames themselves it rises 0.27 % more than that in PHerc1545 and PHerc1203, and 0.31 % more in PHerc0841. The published volumes used the recorded value, so views from opposite sides are laid on each other about 1.3 voxels out of line. The organisers found the same and are releasing corrected volumes scroll by scroll; see below.

## How this relates to vc_tomography

The organisers' toolkit [vc_tomography](https://github.com/ScrollPrize/villa/tree/main/foundation/vc_tomography) came first and does more. We read its code and documents on 26 December 2026 (commit ecd2c46; the newest version of the repository that day had no change in that folder) and ran it next to this tool. **Rebuilding only the points of a sheet is not our idea:** their command `vc_tomography_composite --projections` does it too, from a tifxyz mesh to layers, "computing only the voxels the layers need".

| | vc_tomography | this tool |
|---|---|---|
| **Finding the geometry** | measures it from the frames | uses their calibrator; ships the result for three scrolls |
| **What it rebuilds** | whole slices, whole volumes, or the layers of a sheet | the layers of a sheet only |
| **Scans** | BM18 pairs, multi-column scans and mosaics, Diamond I12 grids | BM18 pairs at 9.4 um |
| **Machine** | written for a graphics card; all but the sweeps also run on a processor | processor only |
| **A thin strip of a sheet, 1.1 million points, 4 cores and 15 GB** | 20.7 min, over 20 GB of memory (swap added); without swap it ran out of memory | 1.5 min, 1.3 GB of memory |
| **The mesh** | in the rebuilt volume's frame | in the published volume's frame, where the existing meshes are |
| **Holes in the mesh** | left empty | bridged, rebuilt and marked in the mask |
| **Output** | float layers, maximum, mean, mask, OME-Zarr | 8-bit layers in the published grey scale, the published layers beside them, mask |
| **Beam** | follows the slightly opening rays | treats rays as parallel |
| **Filters** | many, with sweeps on a graphics card | the published recipe only (Paganin 1000, unsharp 4 at 1.2) |

On that strip the two give the same picture (correlation .991, [evidence](evidence/README.md#3-against-the-organisers-own-rebuild-pherc1203-organisers_rebuild)). If you have a graphics card, use theirs: it is the more general and the more exact tool. If a rebuilt volume of your scroll is already in the public bucket, you need neither, because on PHerc1203 that volume is about as sharp as what this tool gives. This tool is for the case in between: an ordinary computer, a mesh on a published volume, and a scroll that has not been rebuilt. On 26 December 2026 that was so for PHerc1545 and PHerc0841.

The calibrator gave no usable answer for PHerc0841, whose two spirals hardly overlap; how we got round that is in [new_scroll/README.md](new_scroll/README.md).

## How we know it helps, and where it misleads

`evidence/README.md` has the pictures, tables and scripts. In short:

- **It helps ink readers on known writing.** On three pieces of PHerc0841 (200 mm2), judged by the organisers' ink map of a sharper scan, three public readers added up find .72, .86 and .91 of the ink at 80 % right, against .64, .84 and .79 on the published layers. A 2.4 um scan sampled at the same points does no better (.71, .85, .88).
- **It also invents.** Counting each reader by itself, 52 stroke parts show only on the rebuilt layers; 38 are real, 3 unclear and 11 not there. One of them closes a letter that is open in the sharper scan.
- **Corrected geometry helps on a second scroll too.** On two sheets of PHerc0139 the same readers find .91 and .69 of the ink on the organisers' own rebuilt volume, against .77 and .64 on the published one. (Two of the readers had been trained on the second of these sheets.)
- **It is as sharp as the organisers' own rebuild**, no more: on PHerc1203 both agree with the 2.4 um scan much better than the published volume does, and nearly equally well.
- **It had a flaw**: circles of false brightness round the rotation axis, found and fixed.

## Limits

- Only ESRF BM18 scans made as a pair of spirals, at 9.4 um. Three scrolls have been tried.
- It sharpens tears and grains as well as ink. A crisper picture is not evidence of a letter by itself.
- A new scroll needs its geometry measured once, with the organisers' calibrator ([new_scroll/README.md](new_scroll/README.md)). Nothing else here needs their toolkit.
- PHerc0841's geometry is partly borrowed from PHerc1545, for the reason given there.
- Meshes are carried from the published volume into the rebuilt frame by a fit to matched places. The places reach from z 7300 to 15400 in PHerc1545, z 12800 to 16000 in PHerc0841 (all its public meshes lie there) and z 6300 to 9500 in PHerc1203. Far outside these heights check that the rebuilt and the published layers still show the same thing; `correlation_with_published` in `settings.json` drops when they don't.
- Rays are treated as parallel. The real beam opens very slightly, which moves the outermost points of the widest scrolls by up to 0.3 pixels; vc_tomography corrects for it.

## Files

`rebuild_sheet.py` is the command. `surface.py` lays out the points, `backproject.py` and `backproject.c` compute them, `grey.py` sets the grey scale, `remote.py` reads the bucket. `geometry/` holds the measured geometry. `new_scroll/` adds a scroll. Code: MIT, see `LICENSE`. Scans: Vesuvius Challenge, CC BY-NC 4.0.
