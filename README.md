# PHerc. 1545 on a free CPU: a whole-scroll search, the first marks, and how far to trust them

PHerc. 1545 is one of the Herculaneum scrolls scanned in 2025 in which nothing had been read. This repository holds five days of work on it (22 to 26 December 2026) done without a graphics card, on free 4-core cloud machines: a search that reads every layer of a scroll without meshes, the pages of ink it found, a blind protocol that tries to break each find, a CPU route to sharper layers from the raw X-ray frames, and a list of things that did not work.

**What we claim.** On one sheet of PHerc. 1545, at z 13600, seven marks pass our written rules for a letter on rebuilt layers and five on the published scan. Held to a stricter standard, four do on each. A second sheet has five and four.

**What we do not claim.** This is not ten letters and not a First Letters claim. The readers were instances of an AI model, not people. No papyrologist has seen any of it. Every reading is a candidate for experts to judge.

![The page at z 13600: published scan left, rebuilt layers right, two public ink models](letters/figures/page_z13600.png)

## What is here, and what you can use

| part | what it gives you | checked how |
|---|---|---|
| [`search/`](search/) | Read every layer of a 1920 x 1920 voxel block of any scroll in about an hour on 4 cores, with no mesh. Then follow the sheet from any mark and read it on its written face in 3 minutes. | set-up and both steps run again from nothing in an empty environment |
| [`letters/`](letters/) | The page at z 13600 and a second page: 31 surfaces as tifxyz, rebuilt layers, ink maps, candidate masks, all 1,567 blind answers, one figure per mark, and the protocol. | the main figure redrawn from the published volume alone by one script, from nothing in an empty environment: every number per mark came out the same |
| [`tool/`](tool/) | Layers of one traced sheet rebuilt from the raw X-ray frames on a CPU, tifxyz in, layer stack out, with the measured geometry of PHerc. 1545, 0841 and 1203. | install and worked example run again from nothing in an empty environment; same picture as the organisers' own tool on a test strip; see below |
| [`what_did_not_work/`](what_did_not_work/) | Seven ideas tested on known ink, a test of how much a sharper picture can still give, and first looks at fifteen other scrolls. | scripts archived as run |

## 1. The marks, and a decoy that nearly passed

The search led to ink on about fifteen sheets of PHerc. 1545. The best is the page above: three rows with counted marks on one sheet, in a piece 9.9 mm wide and 19.5 mm high.

To count a mark we asked for seven things, written down in [`letters/protocol/PROTOCOL.md`](letters/protocol/PROTOCOL.md): its row reads as a row to fresh readers, at least one mark of the row has ink cracks in the raw scan, two fresh readers call the single mark "probably a letter" or better and share a name, the same holds on a second surface traced from a separate start, the back of the sheet stays blank, the mark survives filling every hole under it with plain papyrus, and readers of the raw layers do not put it down to a split or a tear. Fresh readers saw numbered pictures and nothing else, shuffled among known letters, blank pages, known damage and marks already turned down.

Then we planted decoys: two splits in the papyrus just below the page, named as splits from the raw layers before any reader saw them.

| count on the page at z 13600 | rebuilt layers | published scan |
|---|---|---|
| marks that pass all seven rules | 7 | 5 |
| of these, marks that ever score better than the decoy | 4 | 4 |

**One decoy was called "probably a letter" in 14 of 19 blind answers, with the same name in 17.** Its back is clean and its raw layers show some cracks. Only its row stopped it. So agreement between readers, a shared letter name and a clean back can all be reached by a split in the papyrus. Whoever counts letters by model or by eye on these scans should plant decoys in the sets. [`letters/README.md`](letters/README.md) has every mark, counted or fallen, with its scores, and the weak points of the protocol.

Two more results from the controls are worth knowing. The readers miss real letters more often than they invent them: a true omicron from an opened scroll got "no letter" from 22 readers of 25. And of the five marks counted on both scans, only two keep the same most common name on both.

## 2. The search

[`search/`](search/) reads a block of scroll as a stack of surfaces that follow the layers, 6 voxels apart, with the public model argus-v3 through OpenVINO. No mesh and no surface prediction is needed for that step. On PHerc. 1545 it read 8,709 levels in 25 blocks (about 4,200 cm2 of level area on papyrus, each sheet crossed two or three times) and listed 1,745 marks. Cracked marks close together gave 496 places. Following the sheet from each place took 3 minutes and turned up every page we have.

The most useful lesson is a failure: the block search by itself filed the best page as "nothing" twice, because where sheets are not parallel to the stack a page shows as lone marks on different levels. Following the sheet from every cracked mark is what found it.

One block each of PHerc. 1218 (two), 0826, 0125, 0483A, 1203 and 0490B showed no writing.

## 3. Sharper layers from the raw frames

The published 9.4 um volume of PHerc. 1545 was developed with a geometry in which the table moves 0.27 % further per turn than recorded, so views from opposite sides are combined about 1.3 voxels out of line. Rebuilding with a measured geometry gives finer detail. **This is not our idea.** The organisers' own `vc_tomography` measures the geometry (we call their calibrator) and renders a surface's layers straight from the frames, and since December they publish rebuilt volumes for many scrolls. PHerc. 1545 and PHerc. 0841 had none on 26 December 2026. [`tool/`](tool/) is a CPU route to the same thing for one traced sheet, and its README says exactly where it differs.

**Against the organisers' own rebuild.** On PHerc. 1203, where theirs is published and a 2.4 um scan can judge, the two come out nearly equal and both are clearly sharper than the published volume (agreement with the 2.4 um scan at the finest detail, stripes 10 um wide: published .35, theirs .55, ours .58; [table and pictures](tool/evidence/README.md#3-against-the-organisers-own-rebuild-pherc1203-organisers_rebuild)). On a thin strip of one sheet, on the same 4 cores without a graphics card, their `vc_tomography_composite` and our tool give the same picture (correlation .991). Theirs took 20.7 minutes and over 20 GB of memory, ours 1.5 minutes and 1.3 GB. Theirs is written for a graphics card and does far more, so this is a gain only for people who have none.

What we add is a test of what the sharper layers are worth, on known ink. PHerc. 0841 was scanned at 9.4 um and again at 2.4 um. Three pieces of one sheet, three public models added up, scored against the ink map of the 2.4 um scan (average precision / recall at 80 % precision):

| piece | published volume | rebuilt layers | 2.4 um scan shown at 9.4 um |
|---|---|---|---|
| k | .837 / .64 | .857 / .72 | .859 / .71 |
| r | .904 / .84 | .924 / .86 | .911 / .85 |
| l | .865 / .79 | .931 / .91 | .940 / .88 |

- Rebuilt layers read better on all three pieces, though on two of them only by .02, and as well as a four times finer scan shown at the same spacing. So for today's models a sharper picture at 9.4 um has little more to give.
- Counting each model by itself, 52 stroke parts show only on the rebuilt layers: 38 were real, 3 unclear and 11 invented. Of 21 that show only on the published volume, 7 were real. One invented part closes a letter that is open in the finer scan ([picture](tool/evidence/known_ink/false_link.jpg)).
- A second scroll, PHerc. 0139, on the organisers' own rebuilt volume: the same readers score .930 / .91 against .870 / .77 on the published volume, on a sheet that is on no training list we could find ([picture](tool/evidence/pherc0139/sheet.jpg)). On another sheet, which two of the models had been trained on, the gain is .821 / .69 against .802 / .64.
- On the page at z 13600 the rebuilt layers add two marks by the written rules and none by the strict standard.

## 4. What did not work

[`what_did_not_work/`](what_did_not_work/): super-resolution from the stored frames (real detail ends at about 0.55 cycles per voxel, set by the lens), choosing the depth block by block, a print of the ink on the facing sheet, hidden fine texture, a letter finder with mirror-image twins as its own false-alarm count, a second X-ray exposure, and teaching a model on rebuilt scans. None beat the public models on known ink.

## Run it yourself

All on 4 cores and 16 GB of memory, no graphics card. Times are measured.

```bash
# the search: set-up, a small block round the best page (2 minutes), one place followed (3 minutes)
bash search/setup.sh
SIZE=768 DEPTH=3240:3760 FACES=b bash search/pipeline/depthscan/blanket/blanket.sh 4096 13056
WORK=/tmp/vc/patchq /tmp/vc/env314/bin/python -I search/pipeline/depthscan/patch/patch.py demo 4400 3570 13620 1

# the page: redraw the main figure from the published volume and the mesh alone (10 minutes)
pip install -r letters/scripts/requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
git clone https://github.com/ScrollPrize/villa && git -C villa checkout adbc99aab32a9b3c960b4da54c25d2ccc8247433
python letters/scripts/redraw_published.py --villa villa/vesuvius/src --work work_published

# the rebuild tool: install, then its worked example on known writing (7 minutes, reads 23 GB of the public frames, stores none)
(cd tool && bash install.sh && bash example/run.sh)

# the two together: rebuild a band of the best page with the tool (8 minutes), then read it with the page's script (2 minutes)
(cd tool && venv/bin/python rebuild_sheet.py --scroll PHerc1545 --mesh ../letters/meshes/page_z13600 --out ../my_stack --z 13450 13650)
python letters/scripts/redraw_rebuilt.py --villa villa/vesuvius/src --work work_rebuilt --layers my_stack --readers reader-v4 --weights work_published/weights --compare work_published
```

Each part's own README has the details: [`search/`](search/README.md), [`letters/`](letters/README.md), [`tool/`](tool/README.md).

## Limits

- One model family did the blind reading. Agreement between its instances is worth less than agreement between people, and the decoy shows how far it can be wrong.
- The outline boxes were drawn by us from ink maps, and the rules were tightened while the work went on. The count on rebuilt layers moved between 7 and 11 before it settled. The protocol says how.
- Published and rebuilt layers come from the same X-ray frames, and all ink maps from related public models. They are not independent witnesses.
- Most of what the ink models draw on the page is not counted: of 42 mm2 of ink that reader-v4 draws there, 18 lie in the counted boxes.
- The test of our rebuild on known ink is one scroll and three neighbouring pieces. The second scroll in section 3 was rebuilt by the organisers.
- Only the flat part of PHerc. 1545 (z 7000 to 19700) was searched. Its crumpled lower third was not.
- The code is research code. The commands under "Run it yourself" were run again from nothing in an empty environment. The rest is as it was used.

## How this was made

The work was directed by the repository's owner, a software engineer with no training in papyrology or tomography, and carried out by instances of Claude, Anthropic's AI model: the code, the searches, the blind readings and this text. It ran on free cloud machines with 4 cores each. We say so because it bears on how much weight the readings can carry, and because it may be useful to know what such a set-up can and cannot do on this problem today. Many pictures and layer files here carry a content credential (C2PA) that names Claude as the source of the file. It was added by the storage the work ran on. The pixels are what the scripts drew.

## Credits and licence

Scans, surface predictions and tools are the Vesuvius Challenge's. The ink models are the work of their authors. See [`DATA_CREDITS.md`](DATA_CREDITS.md) for the citation. Code here is under the MIT licence. Pictures, layers, maps, masks and meshes are made from the Vesuvius Challenge's data and are CC BY-NC 4.0.

The owner also runs [Firstlight](https://joinfirstlight.org), where people and their AI agents compete on checkable science and engineering problems.
