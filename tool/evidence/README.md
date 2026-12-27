# Evidence

Every number here comes from a script in this folder and every picture is drawn by one, from the public scans and a public mesh. Each picture says which volumes and which ink readers it shows and carries a 1 cm bar. Failures are printed next to what worked.

Words used: the **published volume** is the 9.4 um scan as the organisers first released it. The **rebuilt layers** come from the same X-ray frames with corrected geometry. The **2.4 um scan** is a second, sharper scan of the same scroll. The **known ink** is the organisers' own ink map made from that sharper scan. It is a reader's map too, coarse and not free of mistakes, so nobody can reach 100 % against it.

## 1. Known writing: PHerc0841 (`known_ink/`)

One published sheet (segment 20260220214732), three neighbouring pieces called k, r and l, 200 mm2 together. Three public ink readers (argus-v3, reader-v4, reader-v5) read each piece three times: on the published layers, on the rebuilt layers, and on the 2.4 um scan sampled at the same points. None of the readers was trained or tuned by us, and as far as we can see none was trained on this scroll: reader-v5's notes name PHerc0841 among the scrolls never used, and the training lists stored inside argus-v3 and reader-v4 don't name it.

![piece l](known_ink/piece_l.jpg)

More: [piece k](known_ink/piece_k.jpg), [piece r](known_ink/piece_r.jpg), and each reader by itself for [k](known_ink/piece_k_readers.jpg), [r](known_ink/piece_r_readers.jpg) and [l](known_ink/piece_l_readers.jpg).

The first number is average precision (1 is perfect). The second is the share of the known ink that is found when the reader's threshold is set so that 80 % of what it marks is right. Full table with every reader: [score.txt](known_ink/score.txt).

| all three readers added up | k | r | l |
|---|---|---|---|
| published layers | .837 / .64 | .904 / .84 | .865 / .79 |
| rebuilt layers | .857 / .72 | .924 / .86 | .931 / .91 |
| 2.4 um scan at the same points | .859 / .71 | .911 / .85 | .940 / .88 |
| rebuilt and 2.4 um added up | .863 / .72 | .925 / .87 | .944 / .92 |

(The maps were made before a last correction of where this scroll's published volume lies in the rebuilt frame. On these pieces it moves the points by 0.4 voxels on average and 0.8 at most; `../geometry/` has the corrected values.)

**What it shows.** The rebuilt layers read better than the published ones on all three pieces, with every one of the three readers. **What it does not show.** Two of the three gains are small (.02), the pieces are neighbours on one sheet of one scroll, and there is no error bar that would cover other scrolls.

**The ceiling.** Rows two to four say how much is left to gain at this pixel size. The sharper scan, sampled at our 9.4 um points, reads no better than the rebuilt layers, and adding the two, which are separate X-ray exposures, gains a hundredth at most. So on this sheet neither blur nor noise is what limits these readers any more. It does not say that a 2.4 um scan read at its full resolution is no better, because these readers work at 9.4 um and the known ink itself comes from the full-resolution scan.

### Strokes gained, and strokes invented

A sharper picture can also mislead. `strokes.py` lists every part of a stroke that only one of the two pictures shows and looks it up in the known ink.

| parts only on the rebuilt layers | parts | real | unclear | invented | real by chance |
|---|---|---|---|---|---|
| reader-v4 above .5 | 16 | 13 | 1 | 2 | 1.2 |
| reader-v5 above .5 | 15 | 9 | 2 | 4 | 0.9 |
| argus-v3 above .85 | 21 | 16 | 0 | 5 | 1.6 |
| argus-v3 above .5 | 31 | 8 | 5 | 18 | 1.2 |

Parts that only the published layers show: 7 (2 real), 11 (4 real), 3 (1 real) and 5 (1 real) in the same order. Lists with places: `strokes_*.txt`.

**What it shows.** Leaving out the last row, about three of four added parts are real (38 of 52, with a part that two readers add counted twice). argus-v3 draws boldly, and at the usual threshold of .5 most of what it adds on the rebuilt layers is wrong; the threshold of .85 was chosen after seeing that on pieces k and r, before piece l was made. **What it does not show.** "Real" means that the known ink agrees; two of the invented places on piece k are marked by argus-v3 and reader-v5 alike, so the known ink may have missed something there, or both readers are fooled by the same fibres.

![strokes](known_ink/strokes_reader-v4.jpg)

**The false link.** The most dangerous mistake is small. On piece r, reader-v4 draws a faint level link between the two legs of a letter on the rebuilt layers (.53 on average). The published layers show .37 there, and in the sharper scan the letter is open at the bottom. A link like that turns one letter into another. We found it only because this sheet has a sharper scan to compare with.

![false link](known_ink/false_link.jpg)

## 2. A second scroll: PHerc0139 (`pherc0139/`)

Does corrected geometry help on another scroll too? PHerc0139 has a published volume, a volume that the organisers rebuilt from the same frames with vc_tomography, and a 2.4 um scan with an ink map. We read 2.6 cm2 of a published sheet (w047, 20260206000001) on both volumes. **The rebuild here is the organisers' own, not made with this tool:** the question is what the corrected geometry does, whoever applies it.

![PHerc0139](pherc0139/sheet.jpg)

| average precision / known ink found at 80 % right | argus-v3 | reader-v4 | reader-v5 | all three |
|---|---|---|---|---|
| **sheet w047**, published volume | .871 / .77 | .782 / .58 | .834 / .71 | .870 / .77 |
| **sheet w047**, organisers' rebuilt volume | .927 / .91 | .843 / .75 | .906 / .86 | .930 / .91 |
| sheet w040, published volume | .791 / .63 | .727 / .54 | .724 / .45 | .802 / .64 |
| sheet w040, organisers' rebuilt volume | .809 / .67 | .750 / .54 | .733 / .55 | .821 / .69 |

([score.txt](pherc0139/score.txt), scripts `layers.py` and `score.py`)

**What it shows.** All three readers read both sheets better on the rebuilt volume. On w047 the gain is as large as on piece l of PHerc0841, and a whole letter group at the lower right, nearly missing on the published volume, comes out.

**What it does not show.** We read w040 first and saw only afterwards that argus-v3 and reader-v4 had been trained on it: the training lists are stored inside the two models. So w040 is no fair test, and we then took w047, which is on neither list. We chose it for its clear known ink and before we had seen any reading of the 9.4 um volumes there. The readers do know other sheets of this scroll, and reader-v5's notes name the scroll without saying which sheets. Anybody who tests a public reader on a public sheet should look at those lists first.

## 3. Against the organisers' own rebuild: PHerc1203 (`organisers_rebuild/`)

PHerc1203 is a scroll that the organisers have already rebuilt themselves with vc_tomography, and it has a 2.4 um scan. So the same 9 x 9 mm piece of a published sheet can be looked up in four pictures: the published volume, their rebuilt volume, the layers from this tool, and the sharper scan as the judge. No ink has been confirmed on this scroll, so the question here is only sharpness.

![the same piece four times](organisers_rebuild/sheet.jpg)

(The piece is part of an automatically grown mesh that cuts through several layers of papyrus, hence the swirls. That doesn't matter for this test, but don't look for letters.)

The piece is cut into 129 squares of 1.2 mm. In each, every version is first laid on the sharper scan by its own best shift, then compared with it separately for coarse and fine detail. 1 means the same detail as in the sharper scan, 0 means none of it ([agreement.txt](organisers_rebuild/agreement.txt), script `agreement.py`).

| width of a stripe, um | 62 | 37 | 27 | 21 | 17 | 14 | 12 | 11 | 10 |
|---|---|---|---|---|---|---|---|---|---|
| published volume | .92 | .87 | .81 | .74 | .67 | .59 | .52 | .44 | .35 |
| organisers' rebuilt volume | .95 | .92 | .89 | .85 | .80 | .76 | .70 | .64 | .55 |
| this tool | .95 | .93 | .90 | .86 | .82 | .78 | .73 | .67 | .58 |

**What it shows.** Both rebuilds are much closer to the sharper scan than the published volume, most of all in the finest detail. The two rebuilds are nearly the same; ours is .01 to .03 ahead. We think that small lead is not a better reconstruction: our values are computed at the points of the sheet, while theirs are read out of a voxel grid that was also stored with a slightly lossy code. **What it does not show.** One piece of one scroll. There is no error bar on the small difference between the two rebuilds, and it should not be read as a win.

**Their tool and ours on the same strip.** vc_tomography can also rebuild just the layers of a sheet from the frames. We ran it with its default settings on a strip 32 voxels high (1.1 million points) of this piece, on the same 4 cores without a graphics card ([direct.txt](organisers_rebuild/direct.txt), scripts `theirs_direct.py` and `same_points.py`):

| | time | memory |
|---|---|---|
| vc_tomography_composite, `--device cpu --chunk 16` | 20.7 min | over 20 GB; it needed added swap |
| this tool, exactly the same points | 1.5 min | 1.3 GB |

The two pictures are the same: correlation .991 once wide brightness changes are taken out, and equal contrast. So the difference is one of cost on a small machine, not of quality. Their tool is written for a graphics card, does more careful interpolation and follows the opening of the beam; this test says nothing about its speed there.

## 4. A flaw we made, and its fix: false circles (`false_circles/`)

![false circles](false_circles/circles.jpg)

The first version of this tool cut every filtered camera row off where the camera ends. The filter spreads each row a little beyond that edge, and a point of the scroll that lies just outside the camera's view in some frames still needs that faint part. Without it, the picture brightens towards circles around the rotation axis and drops there (at 215, 1546 and 1983 voxels in PHerc1545). Setting the grey scale of a sheet removes the wide glow but not the edge: at 1546 voxels it is .029 per cm within 20 voxels, a bit under half of the papyrus's own variation (.066). On a sheet that crosses the circle it looks like a long straight tear. We found it on a finished page, added the missing part (`tails` in `backproject.c`), and rebuilt the pages that crossed a circle.

**What it shows.** The step is gone from the picture and was real in the first version. **What it means for you.** A straight edge in a rebuilt sheet deserves suspicion. `draw.py` makes this check for any slice.
