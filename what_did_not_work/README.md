# What did not work

Written so that others can skip these, or do them better. Every idea was tested first on ink that is known, before it was allowed near an unread scroll. The scripts are in [`scripts/`](scripts/) exactly as they were run, with the paths of the machine they ran on. They are a record, not a tool.

Test bed for sections 1 to 8, unless a section names another scroll: PHerc. 0841. It was scanned with the same settings as PHerc. 1545 (9.4 um voxels) and again at 2.4 um, and the organisers' ink map from the 2.4 um scan serves as the reference ("known ink"). One published sheet, z 14410 to 15450, cut into three pieces k, r and l. Models: reader-v4, argus-v3 and reader-v5, untouched, their outputs added up. Scores are average precision and, after the slash, recall at 80 % precision.

Limits of all of it: one scroll, three neighbouring pieces, and a reference that is itself a model's map of a finer scan, not a transcript.

## 1. A sharper picture cannot help today's models much further

The 2.4 um scan was sampled on the same sheet points at 9.4 um spacing and read by the same three models.

| piece | published volume | rebuilt from raw frames ([`../tool/`](../tool/)) | 2.4 um scan shown at 9.4 um |
|---|---|---|---|
| k | .837 / .64 | .857 / .72 | .859 / .71 |
| r | .904 / .84 | .924 / .86 | .911 / .85 |
| l | .865 / .79 | .931 / .91 | .940 / .88 |

Every model by itself, and the script: [`../tool/evidence/known_ink/`](../tool/evidence/known_ink/score.txt).

The rebuilt layers already give these models what a four times finer scan gives them at this spacing. More work on geometry, sharpening or noise will not raise what they find. What is still lost is lost in the models, in detail finer than 9.4 um, or was never there.

## 2. Super-resolution from the stored frames

The camera's 4.68 um pixels were merged two by two before the frames were stored. A spiral scan sees each spot at ever-changing offsets, so finer detail could add up. We rebuilt a cube on a half-voxel grid, keeping the frames' repeated spectrum (`sheetsr.c`, `gate.py`), and compared it with the 2.4 um scan by spatial frequency (`cmp.py`).

| cycles per voxel (0.5 is the old limit) | .425 | .475 | .525 | .575 | .625 |
|---|---|---|---|---|---|
| agreement with the 2.4 um scan | .75 | .62 | .39 | .21 | .10 |

The plain rebuild on the same fine grid gives the same numbers. So there is real detail past the old limit, but only to about 0.55 cycles per voxel, and the blur of the lens, not the pixel size, sets the end. Dropped.

## 3. Choosing the depth of each block ("focus")

argus-v3 on piece l at 22 depths (`focus.py`). Being 6 voxels off the written face costs a third of the average precision on one side and a tenth on the other (.86 at the face, .55 at -6, .76 at +6). But choosing the best depth for every 1.5 mm block with the answer in hand gives only .893 against .869, and choosing it by the strongest reading makes things worse (.66). Worth doing to fix a surface known to be off. Not a new way to read.

## 4. A print of the ink on the facing sheet

Brightness and texture of 97 layers, 48 either side of the face, against the known ink, with the ink map moved at random as the control (`depthsig.py`). Piece l showed something 24 and 42 voxels away at 3 to 4 sigma. The other two did not. Nothing repeats.

## 5. Hidden fine texture

The band between 0.26 and 0.50 cycles per voxel is about 90 times fainter than the coarse shapes. A small network that adds to the three models' sum was taught on two pieces and scored on the third (`hid.py`). Even on the rebuilt layers it made piece l slightly worse (.911 with the fine band, .914 without, the models alone .931). With 130 mm2 of teaching ink this is not proof that the band is empty.

## 6. A letter finder that counts its own false alarms

A small network sees only made-up faint Greek letters laid into real blank papyrus as argus-v3 draws it (`letters.py`, `ltrain.py`). Sixteen lopsided letters also get a mirrored or upside-down twin that no scribe writes, taught equally often. On a real page the number of twins it reports estimates the number of false letters.

- 56 named letters on PHerc. 0009B: from the 9.4 um scan 19 right at first guess and 41 within three guesses, from the sharp scan 34 and 49.
- Three whole pages of known text, 9.4 um scan, letters that have a twin against twins: 18 against 7 at strength .6 and up, 39 against 20 at .45 and up. So a third to a half of its confident finds are false.
- All 69 pieces of sheet read so far on PHerc. 1545, some of them overlapping: 12 letters against 7 twins. The surplus of 5 is no more than chance allows.

It knows no more than an eye does. The twin count is the part worth keeping: it is a cheap, built-in false-alarm rate for any letter finder.

## 7. A second, independent X-ray exposure

Rebuilt layers and the 2.4 um scan at our spacing are two separate exposures. Adding the models' outputs on both (`ens2.py`): .863 / .72, .925 / .87, .944 / .92 against .857 / .72, .924 / .86, .931 / .91 for the rebuilt layers alone. Noise is not the limit.

## 8. Teaching a model on rebuilt scans

The public models were taught on the older, blurrier volumes. argus-v3 was taught further on four sheets of PHerc. 0139 (20 cm2, rebuilt volume, labels from its 2.4 um scan) and scored on sheets we had not taught it on (`ft139.py`, `fifth.py`, `readft.py`). The fifth sheet of 0139 (w040) and one of the four (w035) are on the training list argus-v3 came with, so only the columns of 0841 are a clean test.

| | fifth sheet of 0139 | 0841 k | 0841 r | 0841 l |
|---|---|---|---|---|
| untouched | .835 / .73 | .861 / .72 | .896 / .80 | .914 / .85 |
| 200 steps | .830 / .73 | .847 / .73 | .870 / .81 | .891 / .83 |

Flat or worse, so it was stopped at 200 of 400 steps. Teaching on the published volume instead (80 steps) gave the same within a hundredth or two. This was a short run on a CPU. A long run on a graphics card was not tried.

## 9. First looks at fifteen other scrolls

With the earlier mesh-based sweep (`../search/pipeline/kit/`), at least eight grown sheets per scroll, about 1 % of it, each read at nine depths with argus-v3: PHerc. 0125, 0175A, 0175B, 0191, 0257, 0268, 0483A, 0483B, 0490A, 0490B, 0800, 0813, 0826, 1203 and 1218. No letters. One full-thickness block each of six of them with the meshless search gave the same answer ([`../search/`](../search/)). Only PHerc. 1545 has shown ink to these models. On PHerc. 1545 the writing sits in a few small places that a 1 % look would have missed, so this says little about what a full search of the others would find.

## Where this leaves the reading of PHerc. 1545

On known writing, rebuilt layers with three models find .72 to .91 of the ink the 2.4 um scan shows, at 80 % precision. Even a perfect model would add only 10 to 40 % more ink on such pages. What could still bring more letters on PHerc. 1545 is papyrus nobody has read (its crumpled lower third, z 1000 to 7000, is untouched), or a finer scan of it.
