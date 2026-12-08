# Big-picture review: race_cars N = 400 in #595

Gemini 4 Neon (high), on `race_cars_scope_brief.md`, at branch head `6823da47`.

## Recommendation

Drop `race_cars` N = 400 from #595's 0 B item. Keep #617 to the fusion of one mapped call's packed
consumers (`chain` M = 3, 5, 9 and `chain_jac` M = 3), confirm with the rerun on `6b7e9d05` that
`race_cars` N = 400 does not regress against main, and leave the #562 cutover unblocked.

Owner: a new issue in the Loop compiler milestone, after #562, covering two capabilities:

1. fusing several mapped calls of different lengths and stage offsets into one interior loop with
   peeled boundary stages;
2. passing constant tables and input slices to calls without copying them in
   `rangeify.materialize()`. This one could be split out earlier as a small issue on its own.

## Findings

1. The diagnosis first posted on #595 misstated the cause. The Hessian is block diagonal, the
   interstage output is read one stage per iteration, and the default lowering recomputes no
   neighbour stage. What blocks `bufferize._fuse` is that three calls, interstage over stages
   0..399, cost over 0..400 and corridor over 1..400, feed one interior store of 399 stages with
   boundary stores for stages 0 and 400. The default lowering aligns them and peels stages 0, 1
   and 400 in `passes/program/fuse_ranges.py`.
2. `rangeify.materialize()` passes only whole inputs by reference, so the constant seed table
   (9,600 doubles) and the `lam_g` slices are copied. That is 76.8 KB of the 268.9 KB caller
   workspace and 19.2 KB of stack, which multi-map fusion alone would not remove.
3. #562's gate does not pin 0 B on `race_cars` N = 400, and Range IR on main already runs the cell
   at 0.94x the default lowering. The first study's 1.20x regression came from reading a dense
   three-term scatter sum as one scatter and is fixed in `6b7e9d05`.
4. No open issue covers either capability (it checked the Loop compiler milestone and #576, #224,
   #614 and #105).
5. #617 already delivers #595's main payoff on `chain` M = 9 (1.25 MB to 0 B of workspace, 3.64 MB
   to 1.78 MB of C, 135.9 s to 12.4 s of Clang).

## Risks

Of keeping the cell in #595: it puts two undesigned passes on the path to #562, risks rebuilding
`fuse_ranges.py`-style peeling in Range IR without a design pass, and mixes them into a focused
change.

Of dropping it: multi-map problems large enough to spill past the 64 KB frame ship at cutover with
caller workspace (`race_cars` N = 400 about 269 KB against 0 B in the default lowering, and about
195 KB of C against 100 KB) until the follow-up lands; and `fuse_ranges.py` leaves the tree at #562,
which git history and the new issue's description cover.
