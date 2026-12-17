# LVLUP visual synchronization — offset sign fix

## One convention across all six algorithms

`offset = Camera B start time - Camera A start time`

- Positive (+): Camera B started later.
- Negative (-): Camera B started earlier.
- Matching local times must satisfy: `time_B = time_A - offset`.

## What changed

- Frame Difference: already used the agreed convention; retained unchanged apart from the convention header.
- ORB: changed temporal matching from `time_B = time_A + lag` to `time_B = time_A - offset`.
- Farneback: reversed the lag slicing so positive offset compares `A[offset:]` with `B[:]`.
- Visual Cross-Correlation: same corrected positive/negative overlap direction.
- Identifiable Event Matching: changed event offset from `time_B - time_A` to `time_A - time_B`, including the event-match CSV proposal.
- Dynamic ORB: included in ground-truth comparison using its first matched offset (`first_offset_a_minus_b_s`).

## Test

Run:
```powershell
python test_offset_sign.py
```

Expected:
```
PASS: B later -> positive offset (+400 ms)
PASS: B earlier -> negative offset (-400 ms)
```

Keep the original five scripts as backups. Replace them with these corrected versions, then rerun all 22 test videos. The sign fix corrects the convention; it does not guarantee each algorithm will estimate the correct magnitude or solve drift/discontinuities.

## Dynamic ORB confidence gate

Dynamic ORB only reports `ALIGNED` when its visual correspondence confidence
is at least `0.20`. The confidence combines pair quality, overlap coverage,
and robust-fit inlier ratio. Below the threshold, it reports
`LOW_CONFIDENCE`, omits frame pairs and segment details, and does not render
an aligned output.
