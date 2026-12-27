# Marks on one page of PHerc1545, and how far to trust them

**Page at z 13600** (scan 20250821151648, x 3480 to 5624, z 12900 to 15108). By our seven rules, seven marks are read as letters on rebuilt layers and five on the published scan. They stand on one traced sheet, on three rows, in a piece 9.9 mm wide and 19.5 mm high (1.9 cm2, `scripts/extent.py`).

**By a stricter standard it is four and four.** A split just below the page that we planted in the sets, shape 6.2, was scored "probably a letter" in 14 answers of 19. Only four of the seven, and four of the five, ever score better than it.

Three things to know first.
- **The readers are fresh instances of one AI model (Claude). No papyrologist has seen the page.**
- This isn't ten letters, and we make no First Letters claim.
- The names are what most readers wrote, not a reading of text. Of the five marks counted on both scans, only 1.2 and 5.1 keep the same most common name.

![The page: published scan and rebuilt layers, both ink readers](figures/page_z13600.png)

Green is counted, dashed orange is not. Left: published scan. Right: rebuilt layers. [The same page from behind](figures/page_z13600_from_behind.png) is the control.

| count | rebuilt layers | published scan |
|---|---|---|
| pass all seven rules, without the lone upright 2.2 | 7: 1.2, 1.3, 1.4, 2.1, 2.3, 2.4, 5.1 | 5: 1.2, 1.4, 2.1, 2.3, 5.1 |
| of these, clear of the false shapes: at least one ink score of 3, or raw cracks 3 | 4: 1.2, 1.4, 2.4, 5.1 | 4: 1.2, 1.4, 2.1, 5.1 |

## Every mark that was put to blind readers

Marks are numbered row.mark from the top left. In each half:
- **ink scores, name**: one score from 0 to 3 per fresh reader, then the name most of them had in their list, "k of n". A reader may name up to three.
- **surfaces**: on how many separately traced surfaces some reader gave 2 or more.
- **raw**: cracks/damage from readers who saw grey layers only.
- **back %**: how much of the front ink also shows from behind, one number per surface. The worst depth is in brackets if over 25.

Scores are all answers for the whole mark, also those from before the last count. Answers for parts of a mark, for boxes cut differently and from two sets with another ink reader are in [readings/readings.csv](readings/readings.csv), marked so.

<!-- table by scripts/make_tables.py -->
| mark | x; z in voxels | mm | rebuilt | ink scores, name | surfaces | raw | back % | published | ink scores, name | surfaces | raw | back % | check it failed, or weak point |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **COUNTED on rebuilt layers** | | | | | | | | | | | | | |
| 1.2 | 4137 to 4375; 13071 to 13357 | 2.4 x 3.4 | **counted** | 2 2 3 2 Η 4 of 4 | 3 of 3 | 3/0 3/0 3/0 3/0 | 5, 4 | **counted** | 2 3 2 2 2 3 Η 6 of 6 | 4 of 4 | 3/1 3/0 3/0 | 4, 3 | weak point: none found; its right foot runs into 1.3 |
| 1.3 | 4383 to 4637; 13140 to 13356 | 2.5 x 2.6 | **counted** | 2 2 2 2 Κ/Χ 3 of 4 | 3 of 3 | 2/1 1/1 2/1 2/0 | 1, 1 | out | 1 2 2 1 2 2 2 Κ 5 of 7 | 3 of 5 | 2/1 2/1 1/1 1/0 | 2, 3 | published scan: the two deciding readers share no letter name (rule 3); weak point: its lower stroke touches 1.2 |
| 1.4 | 4652 to 4795; 13124 to 13388 | 1.5 x 2.8 | **counted** | 1 3 2 2 Α/Λ 3 of 4 | 2 of 2 | 3/0 3/0 3/0 | 5, 5 | **counted** | 1 2 2 Ι/Ν 2 of 3 | 2 of 2 | 3/0 3/0 | 6, 10 | weak point: its right arm runs along the torn edge and shows no cracks; other names on the published scan |
| 2.1 | 3852 to 4078; 13532 to 13785 | 2.9 x 2.5 | **counted** | 1 2 2 1 2 2 Τ 5 of 6 | 2 of 2 | 1/0 2/0 2/0 1/0 2/0 | 12 (26), 5 | **counted** | 2 1 2 1 2 3 Ζ 5 of 6 | 3 of 4 | 1/1 1/1 1/0 1/1 | 2, 2 | weak point: argus-v3 draws two level bars that hardly join; no better than 6.2 on rebuilt layers |
| 2.3 | 4236 to 4454; 13511 to 13791 | 2.6 x 2.8 | **counted** | 2 1 2 2 2 Η 4 of 5 | 2 of 2 | 0/0 1/1 1/0 1/0 | 8, 9 | **counted** | 2 2 Υ 2 of 2 | 2 of 2 | 1/0 1/0 | 5, 4 | weak point: few cracks, drawn in pieces, other names on the published scan; no better than 6.2 on either scan |
| 2.4 | 4440 to 4699; 13546 to 13753 | 2.6 x 2.3 | **counted** | 3 3 3 Ο 3 of 3 | 2 of 2 | 2/1 3/1 1/1 2/1 2/1 | 6, 7 | out | 1 2 1 2 1 2 Ν/Υ 4 of 6 | 2 of 4 | 2/1 2/1 2/0 2/1 | 8, 8 | published scan: one deciding reader of two gave it 1 (rule 3); weak point: reader-v4 draws two slanting strokes and no ring |
| 5.1 | 4457 to 4711; 14787 to 14971 | 2.6 x 2.4 | **counted** | 2 3 3 2 C/Ο 4 of 4 | 3 of 3 | 2/0 2/0 1/0 1/1 1/0 1/0 | 14, 16, 15 (27), 20 (27) | **counted** | 2 2 3 C/Ο 3 of 3 | 2 of 2 | 1/0 2/0 1/0 | 18 (30), 20 | weak point: a dark spot shows from behind at its lower left, and the left half of its lower bar is a split without cracks |
| **PASSES, a lone upright, not counted** | | | | | | | | | | | | | |
| 2.2 | 4119 to 4210; 13507 to 13795 | 1.5 x 2.8 | passes | 2 2 2 Ι 3 of 3 | 2 of 2 | 1/0 1/0 1/0 1/0 | 17 (30), 18 (34) | passes | 2 2 Ν 2 of 2 | 2 of 2 | 1/0 1/1 1/0 1/0 | 8, 10 | passes the seven rules on both scans, but a lone upright is not counted as a letter |
| **FALLEN** | | | | | | | | | | | | | |
| 1.1 | 3906 to 4110; 13154 to 13432 | 2.3 x 2.9 | out | 2 2 2 2 2 2 1 Τ 6 of 7 | 3 of 3 | 1/0 1/0 1/0 2/0 2/0 | 23 (45), 5, 31 | out | 2 2 2 2 Υ 3 of 4 | 3 of 3 | 1/0 1/0 | 22 (41), 28 (49), 29 | the back shows: 29 % and 31 % of the front on a surface fitted through ten fresh traces (limit 25 %); one reader of seven gave it 1 on rebuilt layers |
| 1.A | 2712 to 3056; 13180 to 13500 | 3.8 x 3.1 | out | 2 2 2 Π/Τ 3 of 3 | 2 of 2 | 3/0 3/1 3/1 | 38 (45), 33 (40) | out | 1 | 0 of 1 | 3/1 |  | the back shows: 38 % of the front (limit 25 %) |
| 1.B | 3072 to 3312; 13020 to 13396 | 2.5 x 3.8 | out | 1 1 1 Ε/Λ 2 of 3 | 0 of 2 | 2/0 2/0 2/0 | 0 | out | 0 | 0 of 1 | 2/0 |  | no reader sees a letter (1, 1, 1), although the ink is cracked |
| 1.C | 3336 to 3552; 13212 to 13396 | 2.3 x 1.9 | out | 1 | 0 of 1 | 0/2 |  | out | 0 | 0 of 1 | 1/1 |  | damage: raw layers 0 cracks, 2 damage; ink 1 |
| 1.D | 3600 to 3904; 13188 to 13428 | 3.3 x 2.3 | out | 2 | 1 of 1 | 2/1 |  | out | not read |  |  |  | left part of 1.1 and spots beside it; one surface only, never shown again |
| 2.5 | 4720 to 4832; 13500 to 13748 | 1.0 x 3.0 | out | 3 2 Ι 2 of 2 | 2 of 2 | 2/0 2/1 | 30 (52), 25 (56) | out | 1 2 2 2 Ν 4 of 4 | 2 of 3 | 2/0 2/1 | 24 (47) | the back shows: 30 % of the front on the first surface (limit 25 %) |
| 2.6 | 4854 to 4993; 13573 to 13741 | 1.3 x 2.2 | out | not read |  |  |  | out | 1 | 0 of 1 | 1/2 |  | ink 1, raw layers damage 2 (one surface) |
| 2.7 | 4928 to 5152; 13540 to 13852 | 2.3 x 3.6 | out | 1 1 | 0 of 2 | 1/0 1/0 |  | out | 1 1 1 Υ 2 of 3 | 0 of 2 | 2/1 |  | no reader sees a letter (1, 1); a torn edge runs along its left half |
| 2.8 | 4842 to 5215; 13732 to 13976 | 3.7 x 3.1 | out | not read |  |  |  | out | 0 1 1 | 0 of 2 | 1/1 1/1 |  | no reader sees a letter (0, 1, 1) |
| 3.1 | 4136 to 4304; 13940 to 14172 | 1.9 x 2.2 | out | 1 1 Α/Δ 2 of 2 | 0 of 1 | 2/0 2/0 | 5 | out | 1 1 1 1 Υ 4 of 4 | 0 of 3 | 1/1 1/2 |  | no reader sees a letter (1 from all six) |
| 3.2 | 4600 to 4946; 13937 to 14213 | 4.0 x 2.7 | out | not read |  |  |  | out | 0 0 1 1 | 0 of 3 | 0/1 1/2 |  | no reader sees a letter (0, 0, 1, 1); the back shows 27 to 39 % on two surfaces |
| 3.3 | 4994 to 5318; 13949 to 14192 | 3.3 x 3.2 | out | not read |  |  |  | out | 1 1 1 Τ/Υ 2 of 3 | 0 of 2 | 1/1 |  | no reader sees a letter (1, 1, 1; its left bar 0, 0) |
| 4.1 | 4639 to 4821; 14290 to 14588 | 2.1 x 2.8 | out | not read |  |  |  | out | 1 0 1 Κ 2 of 3 | 0 of 2 | 1/1 |  | no reader sees a letter (1, 0, 1) |
| 4.2 | 4848 to 5040; 14324 to 14588 | 2.3 x 2.5 | out | 2 2 Ρ 2 of 2 | 2 of 2 | 1/1 1/1 1/1 | 9, 22 | out | not read |  |  |  | the back shows in the third ink reader: 57 % |
| 4.3 | 5072 to 5361; 14318 to 14561 | 3.0 x 2.3 | out | 2 2 1 1 Η/Κ 4 of 4 | 2 of 3 | 3/0 3/0 2/1 2/1 3/0 3/0 | 17 (37), 15, 17 (30) | out | 2 2 1 1 Η 4 of 4 | 2 of 3 | 2/0 2/0 3/0 3/0 | 7, 10, 9 | ink 2 and 2 on surfaces that slip onto the sheet behind; on the surface that stays on the sheet ink 1 and 1, although the ink is cracked |
| 4.4 | 5328 to 5538; 14400 to 14596 | 2.1 x 2.0 | out | 1 1 1 Ο/Υ/Ω 2 of 3 | 0 of 2 | 1/1 1/1 1/1 1/1 | 1, 15 (40) | out | not read |  |  |  | no reader sees a letter (1, 1, 1) |
| 5.2 | 4679 to 4900; 14748 to 14890 | 2.2 x 1.6 | out | 1 1 Γ/Τ 2 of 2 | 0 of 1 | 2/1 1/0 | 16, 20, 13 | out | not read |  |  | 25 (26) | no reader sees a letter (1, 1) |
| 5.3 | 4950 to 5102; 14762 to 15005 | 1.5 x 2.4 | out | 2 2 2 3 2 2 Γ/Τ 6 of 6 | 3 of 3 | 1/0 1/0 1/0 0/0 2/0 2/0 | 9, 3, 9, 11 | out | 1 | 0 of 1 | 0/0 2/0 2/0 | 1 | no better than the false shape 6.2 in the same sets (rebuilt); published scan: ink 1 |
| **FALSE SHAPES** | | | | | | | | | | | | | |
| 6.1 | 4516 to 4660; 15251 to 15449 | 1.4 x 2.1 |  | 1 1 Α/Λ 2 of 2 | 0 of 1 | 2/0 1/0 | 5 |  | not read |  |  |  | split in the papyrus, named so from the raw layers before any blind reader saw it |
| 6.2 | 4683 to 4864; 15276 to 15451 | 1.7 x 1.9 |  | 2 2 2 2 2 2 2 2 1 Ο 8 of 9 | 1 of 2 | 2/1 2/1 1/1 1/1 1/1 1/1 2/1 2/1 1/1 1/1 1/0 | 1, 5 |  | 2 1 1 2 2 2 1 2 2 1 Ο 9 of 10 | 1 of 2 | 1/1 1/1 1/0 1/0 1/1 1/0 1/1 1/1 1/1 1/0 | 1 | split in the papyrus, named so from the raw layers before any blind reader saw it |
| next sheet | 4376 to 4817; 14374 to 14598 | 4.4 x 2.2 |  | 1 | 0 of 1 | 1/1 |  |  | 1 | 0 of 1 | 1/1 |  | the back of the next sheet, x and z on that sheet |
<!-- end of table -->

Raw answers: [readings/readings.csv](readings/readings.csv). Backs and tear tests: [measured.json](measured.json). Controls: [tables/controls.md](tables/controls.md). Rules and their weak points: [protocol/PROTOCOL.md](protocol/PROTOCOL.md).

## What the fallen marks and false shapes tell

- **6.2 is a split, and it nearly passes.** 19 single pictures: fourteen 2s, five 1s, never a 3, and the same name in 17 of 19 answers. Its back is clean and its raw layers show some cracks. It fails on its row. So agreement on a name doesn't prove a letter.
- **1.3, 2.1 and 2.3 on rebuilt layers, and 2.3 on the published scan, score no better than 6.2.** They count only because their rows read as rows.
- **5.3 is the hardest exclusion.** Every reader gave it 2 or more on rebuilt layers, one a 3, all with the same names. We put it out because in the deciding sets it scored no better than 6.2, by a rule written before those sets were opened.
- **4.3 fell to a wrong surface.** It read 2 and 2 while two traces slipped onto the sheet behind. On the right surface it reads 1 and 1, on both scans.
- **1.1 fell to its back**, and stayed out on a surface fitted through ten fresh traces. That verdict depends on the surface, as the next point shows.
- **The backs, measured once more.** For this entry `scripts/measure.py` read the published scan at five depths on the one-piece surface ([table](tables/back_over_depths.csv)). All five published marks stay within the 25 % limit: 1.2, 1.4, 2.1 and 2.3 at 2 to 10 %, but 5.1 only just, at 24 %. 2.5, 3.2 and 5.2 are over it, at 27, 37 and 28 %. 1.1 passes there with 8 %, because its front keeps rising towards the reader and only the two outermost depths count. It stays out, since the rule asks for every surface, but it's a closer call than the table suggests.
- **1.3 and 2.4 count on rebuilt layers only.** On the published scan the two deciding readers shared no name for 1.3, and one gave 2.4 a 1.
- **The published count was decided by two new ink readers and two new raw readers** (sets 212 to 215), after the boxes had been redrawn on the rebuilt layers. An earlier published count, with boxes drawn on the published ink maps, gave three.
- **Another ink reader picks other marks.** With reader-v4 trained further on other pages, five pass on the published scan too, but they are 1.2, 1.3, 2.1, 2.4 and 5.1. Only 1.2, 2.1 and 5.1 pass both ways.

## One figure per mark

Each shows the published scan above and the rebuilt layers below: both ink readers from front and back, then raw layers -3 to +2.

| counted | passes, not counted | fallen | false shapes |
|---|---|---|---|
| [1.2](figures/mark_1.2_counted.jpg), [1.3](figures/mark_1.3_counted.jpg), [1.4](figures/mark_1.4_counted.jpg), [2.1](figures/mark_2.1_counted.jpg), [2.3](figures/mark_2.3_counted.jpg), [2.4](figures/mark_2.4_counted.jpg), [5.1](figures/mark_5.1_counted.jpg) | [2.2](figures/mark_2.2_not_counted.jpg) | [1.1](figures/mark_1.1_not_counted.jpg), [2.5](figures/mark_2.5_not_counted.jpg), [4.3](figures/mark_4.3_not_counted.jpg), [5.3](figures/mark_5.3_not_counted.jpg) | [6.1](figures/false_shape_6.1.jpg), [6.2](figures/false_shape_6.2.jpg) |

The clearest counted mark beside the best false shape:

![Mark 1.2](figures/mark_1.2_counted.jpg)

![False shape 6.2](figures/false_shape_6.2.jpg)

These pictures were drawn for this entry on one surface that follows the whole page. The blind readers saw the same kind of maps on the separate surfaces. Four of the pictures they got: [ink, mark 1.2](figures/seen_by_readers/ink_mark_1.2_published.jpg), [ink, false shape 6.2](figures/seen_by_readers/ink_false_shape_6.2.jpg), [raw layers, mark 1.2](figures/seen_by_readers/raw_mark_1.2.jpg), [raw layers, false shape 6.2](figures/seen_by_readers/raw_false_shape_6.2.jpg).

## Check it yourself

You need Python 3.13, 4 cores, 16 GB of memory and no graphics card. `pip install -r scripts/requirements.txt`, then get the organisers' model code:

```
git clone https://github.com/ScrollPrize/villa && git -C villa checkout adbc99aab32a9b3c960b4da54c25d2ccc8247433
python scripts/redraw_published.py --villa villa/vesuvius/src --work work_published
python scripts/redraw_rebuilt.py   --villa villa/vesuvius/src --work work_rebuilt --compare work_published
```

The first script uses nothing of ours but the mesh and the outline boxes. It cuts the layers from the public scan, fetches the two public ink readers and draws the page. That took 10 minutes on 4 cores, and `--readers reader-v4` alone takes 5 to 6. We ran the reader-v4 half from a copy of this folder with a fresh Python install and got the same numbers per mark. They're in [numbers_published.csv](tables/numbers_published.csv) and [numbers_rebuilt.csv](tables/numbers_rebuilt.csv): ink area and back per mark, on the one-piece surface.

The second does the same from `layers/page_z13600`, or from your own stack made with the rebuild tool (`--layers DIR`). `read_row6.py` and `make_figures.py` redo the figures, `make_masks.py` the masks, `make_tables.py` the tables from the readers' answers, `measure.py` the backs, `extent.py` and `ink_outside.py` the areas in this text.

## What is in the folder

| folder | content |
|---|---|
| figures/ | every picture, drawn by the scripts |
| tables/ | [this page](tables/page_z13600.md), [controls](tables/controls.md), [lower sheet](tables/lower_sheet.md), [other pages](tables/other_pages.md), [backs over five depths](tables/back_over_depths.csv) |
| readings/ | every blind answer, one per line |
| protocol/ | the rules on one page and the exact instructions the readers got |
| meshes/ | all surfaces as tifxyz, [listed here](meshes/README.md) |
| layers/ | rebuilt layers, 17 per stack |
| maps/ | ink maps of the page as 8-bit pictures, 255 = certain ink |
| masks/ | one mask per counted mark: **unreviewed candidate labels, drawn from the ink readers' own output** |

The .tif, .png and .jpg files carry a content credential (C2PA) saying that Claude provided them. It was added when they were stored and leaves the pixels as the scripts wrote them. OpenCV may print a harmless warning about tag 52545.

## Lower sheet of the four-line page, in short

A second page (x 4900 to 5765, z 13380 to 15350), another sheet, so its marks don't add to the ones above. By the seven rules **five on rebuilt layers and six on the published scan; clear of the false shapes, five and four**. They stand in 8.6 x 19.8 mm on four lines. [Table](tables/lower_sheet.md), surfaces `lower_*` in meshes/.

Its limits:
- The best mark, on line -1, scored 1 or 2 on two surfaces that lay off the sheet, and 3 every time on two fitted ones. Its answers from the first two are void. Those two share traces, and all their starts lie within 2 mm.
- Between line -1 and line 1 the papyrus is crushed. That both lie on one sheet rests on traces and cuts there.
- One mark on line 1 is void, because its long stroke lies on a loose ply. A lone upright beside it isn't counted.

## Limits

- Boxes were drawn by us from ink maps before readers saw anything. The rules were tightened as we went; the protocol says how the count moved.
- Both scans come from the same X-ray frames, and all ink maps from related public readers. They aren't independent witnesses.
- **Most of what the ink readers draw here isn't counted.** On rebuilt layers reader-v4 draws 42.4 mm2 of ink on this page: 17.6 inside the seven counted boxes, 19.1 only in boxes that did not count, 5.8 outside every box (`scripts/ink_outside.py`). An earlier check found the uncounted ink cracked too, with a clean back (that log isn't in this folder). So cracks and a clean back alone don't separate the counted marks from the rest.
- Mark 5.1's lower bar follows a level split on its left half. Without that bar its reader named other letters.

Code: MIT. Layers, maps, masks, meshes and figures are made from the PHerc1545 data of the Vesuvius Challenge and are CC BY-NC 4.0. The citation is in [DATA_CREDITS.md](../DATA_CREDITS.md).
