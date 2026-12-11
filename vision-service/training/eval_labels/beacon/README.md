# Beacon on/off labels (S4PT-68, S4PT-69; D2)

Track-level labels for FR-07 (are the beacons of an emergency vehicle active?), made by eye
on roof contact sheets (`atlas_training.beacon sheets`). They contain video IDs, track
numbers, times and notes only; the videos and the mined frames stay outside Git
(`D:/code/atlas-data/labeling/beacon_<set>/`) and are never published.

| Folder | Videos | Use | Labelled tracks |
| --- | --- | --- | --- |
| `train/` | tr3, tr4 (training videos) | training of beacon_v1 and beacon_v2; 47 tracks of held-out training videos for validation | 580 |
| `dev/` | dev2 | choosing the rule (beacon_v1, beacon_v2) | 167 |
| `test/` | test2 + test3 (held out) | measured once with beacon_v1 (`RESEARCH.md`, "Beacon state") | 509 |
| `test4/` | test4 (held out, S4PT-69) | measured once with beacon_v2_crop | 424 |
| `test5/` | test5 (held out, S4PT-69) | measured once with beacon_v2_crop | 820 |

Files per folder:

- `labels.csv`: `video,track,kind,beacon,note`. `kind` is `ambulance`, `police`, `fire`,
  `other_ev` (another vehicle with a beacon, e.g. road service), `vehicle` (no beacon) or
  `skip` (the track jumps between vehicles, a caption, a person, blur). `beacon` is `on`
  (flashing in the track), `off` or `unclear`. Tracks with `skip` or `unclear` are not
  scored.
- `tracks.csv`: what the miner found per track (frames, ambulance classifier mean and
  maximum, `source` = `classifier` candidate or `lit` hard negative, start and end second,
  box width). It ties a label to the mined frames.
- `train/engine.csv`: the 112 training tracks that beacon_v1 called "on", labelled for the
  beacon_v2 data engine.

**Held-out sets are labelled blind.** The test sheets show the ambulance classifier score and
the lit red/blue share of the roof, never a beacon classifier score. The test4 and test5
labels are committed before the beacon classifier is run on those videos, so the
history shows that they were not changed after the score was known. Which tracks were looked at follows
a fixed rule: every classifier track with mean ambulance score >= 0.3 and every `lit` track
(the most lit roofs per video).

**test4 rules (03.12.2026).** `on` only when the light visibly changes between frames (lit
in some, dark in others) or the vehicle body is lit alternately red and blue at night; a
light that is lit in every frame, or a whole image with one constant tint (a video
effect), is `unclear`. Daytime emergency vehicles without a visible light are `unclear`,
not `off`, because compressed daytime video often does not show a lit beacon. A car or bus
that is only lit by the flashes of another vehicle is `vehicle,off`. CIg2aDtYqEk is
excluded from test4 (the ambulance appears only in blurred inserts), so its tracks are
`skip`.

**Leakage check (03.12.2026, S4PT-69).** Four test4 videos share footage with training,
development or earlier test videos, or with another test4 video (`eval_labels/test4/labels.json`,
`_excluded`). Their tracks were changed to `skip` after the check and before any beacon
score; the note keeps the label they had.

**test5 (04.12.2026).** Same rules as test4. The tracks of the 48 videos kept in test5 were looked at; the
26 videos excluded from test5 (`eval_labels/test5/labels.json`, `_excluded`, 18 of them by the
leakage check) have all their tracks as `skip` with the note "video excluded from test5" or the
old label. Emergency vehicles with the beacon on: 48 ambulances, 4 police, 2 other; 186
look-alike vehicles are `off`.

**Limit.** Emergency vehicles with the beacon clearly off are rare (test: 5, test4: 0, test5: 0), so
precision on held-out videos is measured mainly against vehicles that look like beacons.
