# Races timed as a round runs them

The calls of [`../races/`](../README.md) raced again, every launch timed
[as a model's round runs it](../../../../../docs/maintainer/route-regret.md#a-launch-as-a-round-runs-it):
with nothing of it left in the caches, behind the kernel that writes its activations.
`fit_relative_selector.py --rounds` takes these times instead of those the same query has under
`../races/`, which stay as they were raced.

A row has the fields of a row of `../races/`, with `"protocol": "round"`. `calls` are the launches of
one timed row: 24 of a weight under 8 MiB, 2 of one over 256 MiB, 8 of any other, on the weights of
different layers. The routes of a call took turns, three of them, and every turn timed the row
without the launch too: `times_us` is the median difference, for one launch. A route whose turns lie
more than 5 % apart was raced once more, and where the two races differ by more than 5 % it is named
in `unstable`.

Raced is the front of the earlier race (`tools/bench/race_front.py`): its eight fastest routes and the
fastest of every other family. The fitter moves the time of a route further back by what a round
added to its family (`as_in_a_round`). What a round adds to each family was measured with
[the rounds of the fit before](../earlier/rounds/README.md).

The RTX 2080 Ti has no archive here: its rounds are the earlier ones.
