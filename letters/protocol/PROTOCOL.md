# How a mark is judged, on one page

**Who reads.** Every score in this folder comes from a fresh instance of one AI model family (Claude). An instance gets a numbered folder of pictures and one page of instructions, and nothing about scroll, place, page or earlier answers. **No papyrologist has seen the page.** All readers are the same model, so their agreement is worth less than that of different people.

**What a reader sees.** Two kinds of sets, each reader one kind only.
1. *Ink sets.* Row strips, 16.8 x 4.3 mm, and single pictures, 4.3 mm square, drawn by two public ink readers (argus-v3, reader-v4) and their average. Scores 0 to 3: no letter, doubtful, probably, clearly. The reader may name up to three letters. Exact words: [instructions_ink_pictures.md](instructions_ink_pictures.md).
2. *Raw sets.* Eight grey layers of the scan, 4.0 mm wide, beside the bare outline of the mark, some mirrored, no ink map. Scores 0 to 3 for a net of fine cracks (dried ink cracks, plain papyrus doesn't) and for damage that would draw the outline by itself. Exact words: [instructions_raw_layers.md](instructions_raw_layers.md).

**How a set is cut.** The outline boxes are drawn first, from ink maps, by us. That step isn't blind. Then the marks are shuffled among controls: known letters of an opened scroll and of other pages, pages without letters, known damage, plain papyrus under the same outlines, the same strip seen from the back, and marks already turned down. A set whose known letters score low or whose empty pages score 2 doesn't count.

**When a mark counts.** All seven must hold.
1. Two fresh readers give its whole row 2 or more, and the row's back 1 or less.
2. At least one mark of the row has cracks that beat 99 % of random blank places on two surfaces, and a raw reader gives cracks 2 or more.
3. Two fresh readers give the single picture 2 or more and share a letter name. If more than two saw it, two thirds must give 2 or more.
4. The same on a second surface traced from a separate start, with a shared name.
5. From behind, the ink reader draws at most 25 % of what it draws from the front, on each surface, as a mean over reading depths -4 to +4.
6. With every hole over 0.08 mm2 filled with plain papyrus, argus-v3 keeps at least half of the outline and a third reader half of its level.
7. The raw readers don't put it down to a split, hole or tear: damage 1 or less from both.

A lone upright stroke isn't counted, because any crack or fold can look like one. A mark that scores no better than a known false shape in the same set can be put out, and three were.

**Numbers for this page (rows 1 to 5).** 55 sets, 31 with ink pictures and 24 with raw layers, 473 answers about its marks and rows. The first ten sets were shared by five instances; from the next one on every set had a new reader. Counted by `scripts/make_tables.py` into [tables/controls.md](../tables/controls.md).

**What the controls scored in those 55 sets.**

| control | answers | score |
|---|---|---|
| pages without letters, row strip | 37 | 0 every time |
| pages without letters, single picture | 31 | 0 in 29, 1 in 2 |
| known damage, single picture | 5 | 1 every time |
| letters of other pages of this scroll, single picture | 53 | 2 or 3 in 47 |
| opened scroll, epsilon and sigma | 29 | 2 or 3 every time |
| opened scroll, pi | 20 | 2 in 2, else 1 |
| opened scroll, omicron | 25 | 0 in 22, else 1 |
| plain papyrus under a mark's outline, raw | 46 | cracks 0 in 43, 1 in 3 |

So the readers miss real letters more often than they invent them. The last lines matter as much as the first: a true omicron got 0 from 22 readers of 25 and never a 2. The controls were reused, so these answers aren't independent of each other.

**False shapes.** Two splits (6.1, 6.2) were named as splits from the raw layers before any blind reader saw them, and one shape is the back of the next sheet. Shape 6.1 scored 1 and 1, the back of the next sheet 1 and 1. **Shape 6.2 scored 2 in 14 of its 19 single pictures, never 3, and 17 of the 19 answers share a name.** So a 2, a shared name and a clean back can be reached by a split. What stops 6.2 is its row: 1, 1 and 1 on the rebuilt layers, 2 and 1 on the published scan (read with a further trained ink reader).

**What is weak in this protocol.**
- We drew the boxes, knew the ink maps, and tightened the rules while the work went on. The count on the rebuilt layers went 8, 9, 11, 9, 8, and 7 without the lone upright. Rules were written down before each set was opened, but they weren't fixed before the first one.
- Rule 1 of the first published count was met at a second try for row 1.
- Some readers noticed that outlines and controls came back. Some instances had a list of our project's note titles in view. It named no result of this page.
- Readers can't tell a row from its mirror image: mirrored rows scored 1, 1, 2, 2, 3, 3, 1.
- Second surfaces share the same scan and the same ink readers. For mark 5.1 the second surface lies within 0.6 voxels of the first and tests only the flattening.
