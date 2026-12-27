# Picture test

Judge by eye from the pictures only. Answer everything here before you open anything else, and do not look for where the pictures come from.

## Is there a line of writing in the strip?

10 numbered strips (s01.jpg to s10.jpg), shuffled. Each shows a piece of an old written surface, 16.8 mm wide and 4.3 mm high, three times one above the other: two computer programs that mark where they think there is ink, and the average of the two. Brighter means more likely ink. The white bar is 2 mm. The strips are the right way up as far as we know. The programs also light up on damage and dirt, so many strips may hold no writing, and some may hold real writing.

For each strip write in strips.json, as {"01": {"score": 0, "letters": "", "count": 0, "notes": ""}, ...}:
- score: 0 no writing, 1 doubtful, 2 probably writing, 3 clearly a line of letters.
- letters: for a score of 1 or more, the Greek capital letters you read from left to right, with a dot for a letter you can't read. Read only what you see. Do not complete a word.
- count: how many letters you think the strip shows.
- notes: one short line, for example which part is clear and which is not.

## Part A: which letter, if any, is in each picture?

13 numbered pictures (t01.jpg to t13.jpg), shuffled. Each shows one 4.3 mm square of an old written surface, drawn three ways side by side: two computer programs that mark where they think there is ink, and the average of the two. Brighter means more likely ink. The white bar is 2 mm. All pictures are the right way up as far as we know. Black areas were not read. The programs also light up on damage and dirt, so many pictures may hold no letter at all, and some may hold a real one.

Look at the shape nearest the middle of the picture. For each picture write in answers.json, as {"01": {"score": 0, "letters": "", "strokes": ""}, ...}:
- score: 0 no letter-like shape, 1 doubtful, 2 probably a letter, 3 a clear letter.
- letters: for a score of 1 or more, the Greek capital letters it could be, most likely first, at most three.
- strokes: one short line on what you see, for example "upright with a bar on top". If it looks like parts of two letters side by side, say so here.

