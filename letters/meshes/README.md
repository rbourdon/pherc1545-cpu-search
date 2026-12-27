# Surfaces

All are tifxyz folders (x.tif, y.tif, z.tif, meta.json): rows run down the page, columns across it, one node every 8 voxels (trace_wide: 20), coordinates in voxels of scan 20250821151648 of PHerc1545 (9.362 um). A value of 0 or less is a hole. They open in VC3D. "Surface" in readings/readings.csv is a folder name here.

| folder | page | what it is | nodes | x | z |
|---|---|---|---|---|---|
| page_z13600 | page at z 13600 | the whole page on one surface, rows 1 to 5; every figure uses it | 58108 | 3480 to 5624 | 12900 to 15108 |
| trace_first | page at z 13600 | median of nine traces; first surface for rows 1 to 4 | 58187 | 2320 to 5888 | 12780 to 14876 |
| trace_A | page at z 13600 | separate trace, rows 1 to 4 | 22975 | 3865 to 5216 | 13077 to 14505 |
| trace_B | page at z 13600 | separate trace, second surface for rows 2 to 4 | 41520 | 3723 to 5889 | 13189 to 14878 |
| trace_C | page at z 13600 | separate trace, row 1 | 33381 | 3280 to 5377 | 12774 to 14450 |
| trace_wide | page at z 13600 | separate trace, rows 1 to 4 | 11641 | 3472 to 6308 | 13110 to 15499 |
| trace_main | page at z 13600 | separate trace, second surface for row 1 | 19955 | 3560 to 4894 | 12960 to 13883 |
| trace_top | page at z 13600 | separate trace, row 1, later replaced | 21660 | 3711 to 5385 | 13004 to 14738 |
| trace_rows1_2 | page at z 13600 | later trace of rows 1 and 2 that follows a dent under mark 1.1 | 17132 | 3813 to 4970 | 13014 to 13886 |
| trace_far_left | page at z 13600 | left end of row 1 | 14189 | 2558 to 3737 | 12802 to 13536 |
| trace_far_left_2 | page at z 13600 | left end of row 1, single separate trace | 11154 | 2311 to 3879 | 12660 to 13595 |
| trace_row4 | page at z 13600 | row 4 on the front of the sheet, where trace_first and trace_B slip onto the sheet behind | 4923 | 4953 to 5596 | 14210 to 14674 |
| trace_row5 | page at z 13600 | separate trace, row 5 | 8113 | 4191 to 5224 | 14659 to 15097 |
| trace_down | page at z 13600 | first surface for row 5 | 22579 | 4034 to 5533 | 14201 to 15312 |
| trace_mid | page at z 13600 | second surface for mark 5.1; lies 0 to 0.6 voxels from trace_down, so it tests the flattening and not the sheet | 12985 | 4253 to 5397 | 14452 to 15298 |
| trace_wide_low | page at z 13600 | second surface for mark 5.3 | 4508 | 4754 to 5406 | 14604 to 15083 |
| trace_row6 | page at z 13600 | row 6 with the two false shapes 6.1 and 6.2 | 9198 | 4003 to 5554 | 14961 to 15633 |
| fitted_row6 | page at z 13600 | smooth surface fitted through three fresh traces, false shape 6.2 | 6072 | 4520 to 5059 | 15033 to 15606 |
| fitted_mark_1.1 | page at z 13600 | smooth surface fitted through ten fresh traces, mark 1.1 | 5846 | 3720 to 4261 | 12980 to 13553 |
| fitted_next_sheet | page at z 13600 | the next sheet behind, smooth surface fitted through three fresh traces, one false shape | 6860 | 4227 to 4957 | 14223 to 14743 |
| lower_sheet | lower sheet of the four-line page | the whole lower sheet on one surface | 51026 | 4412 to 6188 | 13240 to 15464 |
| lower_line1_U1 | lower sheet of the four-line page | line 1, first surface | 25867 | 4523 to 6150 | 13995 to 15000 |
| lower_line1_L3 | lower sheet of the four-line page | line 1, second surface | 9004 | 4843 to 6068 | 14034 to 14644 |
| lower_R2 | lower sheet of the four-line page | lines 2 and 3 | 24975 | 4953 to 6200 | 14479 to 15895 |
| lower_B | lower sheet of the four-line page | lines 2 and 3 | 58295 | 4109 to 6263 | 14223 to 16109 |
| lower_M1trace | lower sheet of the four-line page | line 2 | 26582 | 4954 to 6203 | 14477 to 15899 |
| lower_T3own | lower sheet of the four-line page | start of line 3 | 8881 | 4570 to 5407 | 14900 to 15474 |
| lower_between | lower sheet of the four-line page | line 3; lies 2.5 to 13 voxels off the sheet at two marks, whose answers are void | 29239 | 4299 to 6216 | 14480 to 15902 |
| lower_m1s | lower sheet of the four-line page | lines -1 and 0 | 15434 | 4504 to 6048 | 13004 to 14339 |
| lower_z52 | lower sheet of the four-line page | line -1; lies 6 to 14 voxels off the sheet under half of the mark, its answers are void | 17633 | 4586 to 6112 | 13074 to 14518 |
| lower_fitted_1 | lower sheet of the four-line page | line -1, smooth surface fitted through four fresh traces | 7055 | 4800 to 5435 | 13240 to 13835 |
| lower_fitted_2 | lower sheet of the four-line page | line -1, smooth surface fitted through two of the four traces | 6970 | 4800 to 5432 | 13240 to 13836 |

trace_top, trace_A, trace_B, trace_C, trace_wide, trace_main and the row 5 traces were started from separate points. trace_first and page_z13600 blend several of them, so agreement between those two is not independent.
