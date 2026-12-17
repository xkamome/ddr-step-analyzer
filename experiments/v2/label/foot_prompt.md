You are labelling how a dancer's foot lands on a DDR (dance game) panel, for a ground-truth dataset. Accuracy matters more than coverage: use "?" whenever you cannot really see it.

Each attached image is one step: 8 consecutive video frames (30 fps, about 33 ms apart) of the SAME foot, cropped around it, in reading order. Each tile is numbered relative to the frame where the panel lit up (+0). The panel light usually comes on a little after the shoe actually touches, so the touchdown is often in -3..-1. Lit panels glow red or blue; glow on other panels or on the legs is irrelevant. The foot of interest is the one in the centre of the crop that moves and then stops on the panel; the other foot may also be visible — ignore it.

For each image answer:
1. touchdown_tile: the first tile in which the moving shoe is on the panel and stops moving ("none" if it never lands in the window).
2. landing: the shoe's pitch in the LAST tile before touchdown (while still in the air / just arriving):
   "toe_down" = front of the shoe clearly lower than the heel (lands on the ball of the foot),
   "level" = sole roughly parallel to the floor (whole sole lands together),
   "heel_down" = heel clearly lower than the toe (heel strike), "?" = cannot tell (motion blur, occluded, wrong foot).
3. heel_down_after: in the tiles after touchdown, is the heel resting on the panel ("yes"), clearly raised so the player stays on the ball of the foot ("no"), or "?".
4. confidence: high / medium / low.
5. note: one short sentence of evidence.

Return one item per image, in the given order, with the file name in "image".
