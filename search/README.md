# Searching a whole scroll for ink on a free 4-core CPU, without meshes

This is the search that found every page of PHerc. 1545 described in [`../letters/`](../letters/). It needs no graphics card and no hand-made segment. It reads the published volume straight from the open data bucket, a block at a time, and ends with a short list of places worth a human look.

It is research code, kept as it was run. Three steps were run again from nothing in an empty environment on 26 December 2026 and are marked TESTED below. The rest is included as it was used, with its limits stated.

## Quick start (TESTED)

A Linux machine with 4 cores, 16 GB of memory, about 15 GB of free disk, `git`, `curl` and [`uv`](https://docs.astral.sh/uv/). No graphics card. A CPU with AMX (`grep -c amx_bf16 /proc/cpuinfo` above 0) is about three times faster than one without.

```bash
bash search/setup.sh
# 1. Read every layer of a small block of PHerc. 1545 around its best page: 2 minutes
SIZE=768 DEPTH=3240:3760 FACES=b bash search/pipeline/depthscan/blanket/blanket.sh 4096 13056
# 2. Follow the sheet through one place and read it on its written face: 3 minutes
WORK=/tmp/vc/patchq /tmp/vc/env314/bin/python -I search/pipeline/depthscan/patch/patch.py demo 4400 3570 13620 1
```

`setup.sh` builds a Python 3.14 environment with pinned versions, fetches the organisers' `vesuvius` package at a pinned commit and the public ink model argus-v3, and converts that model to OpenVINO. Everything lands under `/tmp/vc`, including a link back to this folder (`/tmp/vc/repo`), because the scripts use fixed paths there. To use another disk, make `/tmp/vc` a symlink to it first.

What the two commands should give is kept in [`example/`](example/):

- Step 1 writes `pipeline/depthscan/blanket/out/PHerc1545_x4096_z13056/`: 135 levels, 14 marks, and one row of three marks at z 13314 to 13539 ([`small_block_top.jpg`](example/small_block_top.jpg), [`small_block_hits.csv`](example/small_block_hits.csv)). Those three lie on rows 1 and 2 of the page at z 13600.
- Step 2 writes `/tmp/vc/patchq/demo/`: a traced sheet of about 4,000 nodes as tifxyz (`mesh/`), 35 raw layers, the ink map, the crack map, a table of marks and [`picture.jpg`](example/follow_one_place_picture.jpg) (ink left, cracks in red right).

![Step 2: a sheet followed from nothing but one coordinate, ink map left, crack map right](example/follow_one_place_picture.jpg)

This first-look picture is deliberately rough. It answers one question: is this mark alone, or are there rows? Counting letters comes later and by a stricter route ([`../letters/`](../letters/)).

## How the search works

**1. Block search** (`pipeline/depthscan/blanket/`, TESTED). One block is 1920 x 1920 voxels wide and as thick as the scroll.

1. Find where the papyrus starts and ends across the layers, from the coarse copy of the scan.
2. Measure the slope of the layers every 8 voxels with a structure tensor of the raw scan.
3. Lay one surface where the layers are neatest, bend it until it follows them, then step outwards both ways, 6 voxels a level, until the papyrus ends. Steps are held between 2 and 11 voxels so levels never cross.
4. Read both faces of every level with argus-v3 through OpenVINO, one thread per core.
5. Write a table of marks (`hits.csv`): any place with 1 mm2 or more of ink above 0.8 on two neighbouring levels, with its size, the number of levels it holds on, how much of it also shows from the other face, and how its cracks rank against 200 random places of the same level. `top.jpg` shows the first 24 beside the raw layer.

A sheet is about 15 voxels thick, so every sheet is crossed two or three times. No mesh is made and no surface prediction is used.

**2. Place list** (`pipeline/depthscan/patch/QUEUE.csv`, `QUEUE2.csv`). Cracked marks of one block that lie within 600 voxels and 12 levels of each other form one place. On PHerc. 1545 this gave 231 places from marks at crack percentile 90 or more, and 265 more from percentile 50 to 90.

**3. Follow the sheet from each place** (`pipeline/depthscan/patch/patch.py`, TESTED). From nothing but the coordinates it fits a small curved patch to the organisers' surface prediction, follows that one sheet outwards (`pipeline/tracer/sheettrace.py`, about 1.3 cm2 in 95 seconds), moves the trace onto the written face, and reads it with argus-v3 and two small crack nets. Three minutes a place on 4 cores.

**4. Judge, trace again, count.** A place with thin strokes, cracks at the face and a blank back is traced a second time from another start, read with a second reader, and only then put to blind readers under the counting rule in [`../letters/`](../letters/).

## What it cost and what it found

Numbers are from `pipeline/depthscan/blanket/out/*/summary.json`. "Papyrus" is level area that lies on papyrus, so each sheet is in it two or three times.

| scroll | blocks | levels read | papyrus, cm2 | marks | result |
|---|---|---|---|---|---|
| PHerc. 1545, z 7040 to 19700 | 25 | 8,709 | 4,197 | 1,745 | every page in `../letters/` |
| PHerc. 1218 | 2 | 710 | 602 | 200 | no writing |
| PHerc. 0826 | 1 | 296 | 296 | 387 | no writing |
| PHerc. 0125 | 1 | 318 | 267 | 163 | no writing |
| PHerc. 0483A | 1 | 366 | 264 | 137 | no writing |
| PHerc. 1203 | 1 | 309 | 241 | 173 | no writing, but only 2 of its 15 strongest marks were followed |
| PHerc. 0490B | 1 | 452 | 164 | 26 | no writing |

One block takes 40 to 95 minutes on 4 cores (20 to 25 seconds a level), about 6 GB of memory and up to 10 GB of disk while it runs. PHerc. 1545's flat part took roughly 25 to 30 machine-hours. The 496 places took about 25 more.

On PHerc. 1545 the block search redrew, untold, every find that earlier mesh-based sweeps had made, and its marks led to the pages at z 8400, z 9150, z 9300, z 13600 and the two sheets near z 15000. On the other six scrolls the marks that were followed were bubbly residue, crust, creases, slits and holes. That is one block per scroll and no proof that those scrolls hold nothing.

## What went wrong, so you can skip it

- **The block search filed the best page as "nothing" twice.** Its levels are one stack. Where sheets are not parallel to the stack a level cuts across a sheet, and a page shows as a few lone marks on different levels, never as a row. Over the page at z 13600 the best level changes by 20 levels from one end to the other. The fix was step 3: follow the sheet itself from every cracked mark. Do not judge a block by its rows.
- **A mark is a place to look, not a letter.** Of 1,745 marks on PHerc. 1545 a few dozen at most were ink. Most are blobs over holes, residue and tears. A mark that holds on 1 or 2 levels is usually a crossing of layers, one that holds on more than 8 is a crack through many layers. Ink held on 2 to 5.
- **Sheets that stand upright are missed.** At the right rim of PHerc. 1545 the sheets turn and stand across x. Run those blocks with the axes swapped (`bash blanket.sh Y0 Z0 x`). `summary.json` reports the share of such papyrus as `other_way`.
- **The ink model draws false rows** where the weave lies more than about 20 degrees off level, and fat blobs on papyrus full of holes (PHerc. 0826 gave three to ten times the mark rate of PHerc. 1545 and no writing).
- **The trace can drop the start mark** or split, and then the picture shows a neighbouring stretch. `near.py` prints how far the nearest read node is from the mark. Above about 60 voxels, look at the raw layers at the start instead.
- **Tests that failed and should not be used to keep or reject a mark:** which way the fibres run under it, film brightness against the papyrus, agreement of the crack nets with the ink model, and filling holes under a mark with blank papyrus. Each was tried on known letters and known false marks and did not separate them.
- **An 8-bit copy of the model** is twice as fast on CPUs without AMX but loses marks at the edge of the papyrus. Look at its finds again with the full model.

## Files

- `setup.sh`, `requirements.txt`: the environment, pinned.
- `pipeline/depthscan/blanket/`: the block search. `blanket.sh X0 Z0 [x]`; `layers.py X Y Z FACE` draws the raw layers under one mark in 30 seconds; `single.py` lists cracked marks that hold on one level; `crk_first.sh` runs the crack nets first. Environment: `SCROLL=PHerc1218` (any scroll in `pipeline/kit/scrolls.json`), `SIZE`, `DEPTH=y0:y1`, `FACES=b`, `JOBS`.
- `pipeline/depthscan/blanket/out/`: the table, summary and top marks of all 32 blocks we read.
- `pipeline/depthscan/patch/`: `patch.py`, `run_queue.sh`, the two place lists, `foldtrace.py` for a trace round a sharp fold, `slit.py`, `near.py`.
- `pipeline/tracer/`: the sheet follower.
- `pipeline/depthscan/onface/`: moves a trace onto its written face and reads it.
- `pipeline/depthscan/fast/`: argus-v3 through OpenVINO.
- `pipeline/extract/crack_finder/`: two small crack nets with their training code. `syn1.pt` was trained only on crack nets drawn by computer and pasted into blank papyrus. `near2.pt` also saw cracks marked by eye on one sheet of PHerc. 1545.
- `pipeline/kit/`: the earlier mesh-based sweep (the organisers' grower from their container, a CPU renderer, the ink models on CPU). Not tested again for this write-up.

## Credits and licence

The scans are the Vesuvius Challenge's "CT Scans of Herculaneum Papyri" (CC BY-NC 4.0, see [scrollprize.org/data](https://scrollprize.org/data) for how to cite). The surface prediction, the `vesuvius` package (MIT) and the tracing tools are the organisers'. argus-v3 is by ruiconte on Hugging Face. No scan data or model weights of others are stored here. The scripts fetch them. Code in this folder is under the MIT licence.
