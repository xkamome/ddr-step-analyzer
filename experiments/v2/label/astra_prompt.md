You are labelling DDR (Dance Dance Revolution) steps for a ground-truth dataset. Accuracy matters more than coverage: answer "?" whenever you cannot really see it.

Each attached image is one step. It has 6 tiles from the same camera, in time order: -0.20 s, -0.13 s, -0.07 s, -0.03 s, +0.00 s, +0.07 s relative to the moment the arrow panel lit up (the machine registered the step).
In the +0.00 s tile the four arrow panels are outlined and labelled: "^" up, "v" down, "<-" left, "->" right (from the player's point of view; the player faces the "^" panel). The panel that lit up for this step is outlined in YELLOW.

For each image answer:
1. foot: which of the PLAYER's feet stepped on the yellow panel — "L" (player's left foot), "R" (player's right foot) or "?". Work it out from the panel layout: the player's left side is toward the "<-" panel, the right side toward "->". The camera may face the player (then the player's left foot appears on the image's right). Track the foot that moves onto / presses the yellow panel across the tiles.
2. part: which part of that foot touched the panel FIRST — "heel", "toe" (front of the shoe / ball of the foot), "flat" (whole sole at about the same time), or "?".
3. confidence: high / medium / low.
4. note: one short sentence of evidence (English).

The image file name (without folder) identifies the step; return it in "image". Return one item per image, in the order given.
