You are helping validate a DDR (Dance Dance Revolution) step-analysis program. The program estimates the player's balance point (whole-body centre of mass, projected straight down onto the floor) from a low camera that sees only the legs, so its estimate is weak. You can see more: please estimate it yourself from the pictures. Accuracy matters more than coverage; say so when you cannot tell.

Each attached image compares two moments of the same play, A (left half) and B (right half), with the time written above each.
Each half has two camera views of the same moment, stacked:
- TOP: a side camera that sees the whole pad and the player's body from the waist/chest down to the feet (the head is cut off). The player is holding the bar with both hands (a white towel is on the bar). Work out yourself which way this camera looks, using the lit panels and the bottom view.
- BOTTOM: a low camera at the player's feet. In this view the four arrow panels are: UP = lower-left panel, LEFT = lower-right panel, DOWN = upper-right panel, RIGHT = upper-left panel. The centre panel (no arrow) is in the middle. LEFT/RIGHT panels light BLUE and UP/DOWN panels light RED when stepped on.

Use pad coordinates in panels: the centre panel is (0, 0); x = +1 is the RIGHT arrow panel, x = -1 the LEFT arrow panel; y = +1 is the UP arrow panel (toward the game screen, in front of the player), y = -1 the DOWN arrow panel. One panel is about 28 cm.

For each image give:
1. a_x, a_y: where the balance point is over the pad at moment A (decimals, e.g. 0.15, -0.30).
2. b_x, b_y: the same for moment B.
3. feet_a, feet_b: where each foot is at A and B, e.g. "L on LEFT, R on centre-right edge".
4. confidence: high / medium / low (for the balance-point positions).
5. note: one or two sentences of evidence (hip position over the feet, lean, weight on one leg, leaning back on the bar, etc.).
Think about the body above the feet, not only the feet: the balance point can stay between the feet while one foot reaches out, or shift onto one leg.

Also, once, in "side_camera": one sentence on where the top camera is and which way it looks (relative to the player and the screen).
Return one item per image, in the given order, with the file name in "image".
