# Ambulance detection results (S4PT-52)

Issue: S4PT-52 · Sprint: S4PT Sprint 4 · Author: Eren Türkan (22070006020)
Related: FR-06, UC-2.1, NFR-04, NFR-05 (false alerts), NFR-02 (frame rate) · Code: branch `task/S4PT-52`,
`vision-service/training/` (README.md, RESEARCH.md)

## 1. Purpose
Test a pre-trained ambulance detector, fine-tune with transfer learning, evaluate on the
same test set, and report against NFR-04 (precision and recall >= 90 % at clip level)
with the remaining gap.

## 2. Data
- Public datasets (Roboflow Universe, CC BY 4.0): emergency_vehicles_detection,
  special_vehicles_small_ds, emergency_vehicles_night (licences checked 12.11 and 19.11).
  Used up to v5g only: their ambulances are foreign (Polish, British, American, Indian),
  so since v5o (06.12.2026) the ambulance class holds Turkish ambulances only (6.4).
- Own labels (Label Studio, local): Turkish traffic and news videos, standard YouTube
  licence, local testing only, never published. Labelling rule: only the physical
  vehicle, also partly hidden or cut off; captions and graphics are never labels.
- Splits by video, so no test video is seen in training. Test sets:
  - frame-level test split (1,099 images, 322 ambulance boxes; 9 Turkish videos),
  - development set: the same 9 Turkish videos, used to choose settings,
  - held-out clip tests: test2 (14 videos) and test3 (35 videos), Turkish videos never
    used for training or tuning (34 with an ambulance, 15 without), labelled as time
    intervals,
  - false-alarm development: 0.88 h of a Sarıyer camera, used to choose the rule,
  - false alarms: 5 h of the İzmir square camera (day and night), never used for
    training or tuning.
- Out of scope: grey patient-transport ambulances (2026 livery), beacon state (FR-07).

## 3. Models compared (frame level, same test set)
| Model | Precision | Recall | AP@0.5 |
| --- | --- | --- | --- |
| Pre-trained (SmartTrafficAI) | 0.44 | 0.59 | 0.49 |
| v1 – v4 fine-tuned YOLO11s | see RESEARCH.md | | |
| v3 (best one-stage) | 0.82 | 0.53 | 0.62 |
| Two-stage, classifier v5e (conf 0.25) | 0.66 | 0.59 | 0.59 |
| Two-stage, classifier v5g (final, conf 0.25) | 0.69 | 0.64 | 0.64 |
| Two-stage v5g at best-F1 threshold | 0.86 | 0.60 | 0.64 |

Turkish test videos only (159 boxes): v3 P 0.78 / R 0.33; two-stage v5e P 0.69 / R 0.54 /
AP 0.58; two-stage v5g P 0.77 / R 0.62 / AP 0.67. Frame-level numbers count every box in
every frame; NFR-04 is judged per clip (Section 6), where one recognised frame run is
enough.

## 4. Key finding
A generic vehicle detector finds 129 of 148 Turkish test ambulances as vehicles; the
one-stage ambulance detector finds 52. The miss is recognition, not detection, so the
final system classifies tracked vehicle crops and decides per track.

## 5. Final system
COCO YOLO11s vehicles (960 px) → ByteTrack → crop classifier v5u (YOLO11s-cls, 224 px,
mean of three seeds, trained with track-mined crops checked by eye; Turkish ambulances
only since 06.12.2026, see 6.4–6.5; v5g before, and Sections 6.1–6.3 and 7 are v5g) →
livery gate (yellow taxi crops are never an ambulance) → track decision: mean p(ambulance) >= 0.7
over >= 5 frames, at most one alarm per place in 30 min (a parked ambulance does not alarm
again) → one alarm per track. Frames read at 5/s, 12.5/s for 3 s while a candidate is in
view (NFR-02).

The rule was chosen only on the development set (9 videos, 16 passages) and on 0.88 h of
a Sarıyer camera without ambulances: 14/16 passages found, 0 false alarms (v5e with the
earlier rule: 13/16 and 44 alarms). It was then applied once, unchanged, to the held-out
sets below. Rejected after measurement: a motion requirement (recall 13→3 of 16),
synthetic night copies (worse at night), requiring a visible beacon light (6–12 of 16).

## 6. NFR-04 at clip level (held-out, 49 videos; 150 with S4PT-69, see 6.1)
Held-out sets: test2 (14 videos) and test3 (35 videos; 25 with an ambulance, 7 of them at
night), Turkish videos never used for training or for choosing the rule, labelled as
time intervals from one-second contact sheets. The chosen rule was applied once
(`atlas_training.report`).

Every alarm outside the labelled intervals was then looked at, for both classifiers. In
test3 the sheets had missed real ambulances (a parked ambulance, one behind police
officers, one entering a KGYS camera at the edge of a video labelled ambulance-free);
those were added as positive and an unclear night van as ignored
(`eval_labels/test3/labels_audited.json`; the labels as first made are `eval_labels/test3/labels.json` and `eval_labels/test2/labels.json`). test2 needed no change: all its alarms outside the
labels are false (a fire engine, an advertising truck, a monument, a red lorry). Only
alarms can be audited this way, so the audit can only add passages a model found; both
label sets are reported.

| v5g (final), test2 + test3 | Labels as made | Audited labels | 95 % interval (audited) | Target |
| --- | --- | --- | --- | --- |
| Videos with an ambulance found (recall) | 31/33 (94 %) | 32/34 (94 %) | 81–98 % | >= 90 % |
| Ambulance passages found | 47/64 (73 %) | 51/68 (75 %) | | |
| Alarms that are real (precision) | 47/78 (60 %) | 51/61 (84 %) | 72–91 % | >= 90 % |
| Ambulance-free videos with an alarm | 6/16 | 5/15 | | |

Previous classifier v5e with the same rule, audited labels: recall 29/34 (85 %, 70–94 %),
passages 42/68 (62 %), precision 42/45 (93 %, 82–98 %), ambulance-free videos with an
alarm 2/15. v5g finds more ambulances (3 more videos, 9 more passages), v5e raises fewer
false alarms. The rule was chosen on the development set, where v5g was better on both
counts, so v5g stays the final classifier; the precision gap is reported, not tuned away
on the test sets. test3 alone (audited): v5g recall 25/26, precision 44/47; v5e 23/26,
36/36.

### 6.1 Extended held-out set (S4PT-69, 04.12.2026: 110 videos with an ambulance)

test4, test5 and test6 (S4PT-69; 101 videos, 76 with an ambulance, leakage-checked against
every training, development and earlier test video) were scored once with the same
classifier and rule (`runs/eval/tracks/run_s69.sh`, `atlas_training.report`). Every alarm
outside the labels was then looked at as for test3 (88 alarm spans, frame with the track
box and a zoomed crop; `eval_labels/s69_alarm_review.csv`): 58 were real ambulances the
2 s labels had missed (far, partly hidden, or between two labelled intervals; one drone
video had only 2 of its passages labelled), 30 are false or unclear (unclear ones are
counted as false). The missed ambulances were added as positive
(`eval_labels/test4|5|6/labels_audited.json`).

| v5g (final), test2 to test6 | Labels as made | Audited labels | 95 % interval (audited) | Target |
| --- | --- | --- | --- | --- |
| Videos with an ambulance found (recall) | 102/109 (94 %) | 104/110 (95 %) | 89–97 % | >= 90 % |
| Ambulance passages found | 233/292 (80 %) | 266/322 (83 %) | | |
| Alarms that are real (precision) | 233/352 (66 %) | 266/304 (88 %) | 83–91 % | >= 90 % |
| Ambulance-free videos with an alarm | 10/41 | 9/40 | | |

Per set (audited): test4 recall 18/20, precision 52/61; test5 27/27, 71/83; test6 (non-news
sources) 27/29, 92/99.

- **Recall** meets the target as a point estimate (95 %); the lower bound of the interval
  (89 %) is just under 90 %, so with 110 videos the target is shown at about the edge.
- **Precision** is 88 % (83–91 %), below the target. The false alarms are signs (a hospital
  sign, shop fronts, a lit kiosk at night), car tail lights next to a reporter, white cars
  and vans, a yellow bus at night, and glare.
- The audit can only add passages the model found, so recall on audited labels is an upper
  bound for what the labels as made would show, and precision on the labels as made a
  lower bound.
- These sets are now used: any classifier or rule change chosen after looking at these
  errors must be measured on a new held-out set (test7) before it is reported.

### 6.2 Final held-out test7 (S4PT-69, 05.12.2026)

After test4–test6, a new classifier was tried on new night and hard-negative data (v5k,
RESEARCH.md); it was not better than v5g on the development data and bench, so the system
is unchanged: v5g with the rule fixed on 23.11.2026. test7 (25 videos, mostly non-news:
motorbike and dashcam views, hospital entrances, filmed from inside an ambulance, night
phone videos; leakage-checked; labels committed before any model ran on them) was scored
once (`runs/eval/tracks/run_s69_test7.sh`). All 44 alarm spans outside the labels were
looked at (`eval_labels/s69_alarm_review.csv`, set test7): 30 were real ambulances the
labels missed, 14 false or unclear (a red car, a gendarmerie van with a beacon, white
vans too far to tell, a car in front of the ambulance, glare; unclear counted as false).
Three videos labelled without an ambulance turned out to contain one (an ambulance
passing close to a motorbike, parked ambulances at two hospital entrances that the labels
had marked as too unclear); they count as ambulance videos in the audited labels
(`eval_labels/test7/labels_audited.json`).

| v5g (final) | test7, labels as made | test7, audited | test2–test7, audited | 95 % interval (all, audited) | Target |
| --- | --- | --- | --- | --- | --- |
| Videos with an ambulance found (recall) | 17/18 | 20/21 | 124/131 (95 %) | 89–97 % | >= 90 % |
| Alarms that are real (precision) | 29/73 (40 %) | 45/58 (78 %) | 311/362 (86 %) | 82–89 % | >= 90 % |
| Ambulance-free videos with an alarm | 4/7 | 1/4 | 10/44 | | |

- **Recall holds on new data**: test7 misses one video (xXiuam3k_jM, night, an ambulance
  blurred in the dark behind a car's windscreen). Over 131 held-out videos recall is 95 %
  (89–97 %), the same as before test7; the target is met as a point estimate and the
  lower bound sits at the edge.
- **Precision is lower on test7** (78 %, 65–86 %) than on test4–test6 (88 %). test7 was
  chosen to be hard (motorbike views through dense traffic of white vans, a gendarmerie van
  with a beacon, night hospital entrances). Over all sets precision is 86 % (82–89 %):
  **the NFR-04 precision target (>= 90 %) is not met**.
- Labels as made give much lower precision (40 % on test7) because 2 s labels miss far,
  brief and parked ambulances; the audit can only add passages the model found, so the
  truth lies between the two columns, closer to the audited one.
- test7 is now used as well. Any later change must be measured on new held-out data.

### 6.3 Precision work after test7 and test8 (S4PT-69, 06.12.2026; v5l tried, not adopted)
To try a precision fix, new videos were split by seed (20261206, stratified by day,
night and local news) into a development set dev3 (14 videos), a training part (14) and
a held-out set test8. test8 (15 videos, 7 with an ambulance, 8 without; 2 excluded, one
of them for sharing footage with a training video) was labelled every 2 s and the labels
were committed before any model ran on it (`eval_labels/test8/labels.json`).

v5g on dev3 (not a held-out score; dev3 is for choosing): 151 alarm spans, every one
looked at; about 25 false, so about 83 % real. Without one video that follows an
ambulance for minutes (LwblEpS_vms, most of the real spans), about 55 % are real. The
false alarms are rears of white minibuses at night, trucks with red and white graphics,
far white cars and tail lights, a yellow bin with red print.

A fix was then tried: v5l = v5g + 1,285 hard-negative crops (gendarmerie traffic cars,
night bus rears, a billboard) and 155 ambulance crops mined from the training part with
v5g and checked track by track. On dev3 it looked better (false spans about 23 -> 10, no
ambulance event lost), but on the bench it raised fewer ambulance tracks (0.729 vs
0.750; night tracks 0.577 vs 0.625). Chosen on dev3, it was scored once on test8, with
v5g on the same videos as the reference (`runs/eval/tracks/run_s69_test8.sh`); every
alarm outside the labels was looked at (`eval_labels/s69_alarm_review.csv`, set test8,
for v5g). One video labelled without an ambulance has two parked ambulances (leWDgLJoiz0),
so test8 has 8 ambulance videos after the audit.

| test8, audited | v5g (final) | v5l |
| --- | --- | --- |
| Videos with an ambulance found | 7/8 | 7/8 |
| Alarms that are real | 45/70 (64 %, 53–74 %) | 39/64 (61 %, 49–72 %) |

**v5l is not adopted; v5g stays.** The dev3 gain did not carry to new videos. Missed:
3--XqgVN8lM (a convoy). False alarms on test8: trucks and cars at night, white vans in
traffic, a school minibus, a black car with beacons.

With test8, all held-out sets test2–test8, audited, v5g: recall **131/139 (94 %,
89–97 %)**, precision **356/432 (82 %, 79–86 %)**. test8 was harder than the earlier sets
(motorbike and dashcam views in dense traffic, night), and it lowers the precision
estimate; the NFR-04 precision target (>= 90 %) is not met.

### 6.4 Real Turkish city cameras and the Turkish-only classifier v5o (06.12.2026)
v5g gave about 38 false alarms per hour on the daytime İBB recordings (2.26 h, two
cameras), almost all on yellow taxis; a team member's run on 5.67 h of other Turkish
street recordings gave 2–9 % precision. Cause: 1,884 of the 5,235 ambulance training
crops came from foreign Roboflow sets (Polish, British, American, Indian ambulances, many
yellow). The ambulance class is now Turkish only (RESEARCH.md).

Camera ibb-s258, daytime, never used for training (every alarm looked at), and the
track benches (Turkish videos):

| Classifier | İBB s258 alarms | real | false | bench day: false / ambulance tracks | bench night |
| --- | --- | --- | --- | --- | --- |
| v5g | 20 | 3 | 17 | 0.011 / 0.750 | 0.009 / 0.625 |
| v5n (yellow foreign removed, taxi negatives) | 3 | 3 | 0 | 0.021 / 0.625 | 0.003 / 0.635 |
| **v5o (all foreign removed, taxi negatives)** | 3 | 3 | 0 | 0.021 / 0.625 | 0.006 / 0.490 |

The three real alarms are two passages of a white Turkish ambulance. v5o was chosen
because the project detects Turkish ambulances only; its cost is recall, most of all at
night, where the foreign night set was most of the night ambulance data. Turkish night
ambulance data is the next need. v5o on the held-out sets test2–test8: pending.

### 6.5 Turkish night data, livery gate and seed ensembles: v5u (07.12.2026)
- **Livery gate** (`atlas_training/livery.py`, `tracks --livery-gate`): a crop with more
  than 10 % yellow and less than 10 % dark pixels is not a Turkish ambulance (taxi). On
  the development crops it removed 104 of 104 taxis and no ambulance.
- **v5p** = v5o + Turkish night ambulances (half of `nightsplit`; the other half is the
  night bench). **v5u** = v5p + Turkish night crops mined from five more YouTube night
  videos. Before training, a frame-embedding leak check against the held-out sets
  (DINOv2, similarity >= 0.85) found two leaks (one video was a held-out test7 video,
  one 40 s piece was in test5); both were removed.
- **Rejected:** v5q, v5r (too many negatives, lower day recall); v5s and v5t (İBB ibb-s269
  rear and top views of ambulances: 6 and 47 false alarms on ibb-s258, white panel vans
  taken for ambulances). ibb-s269 data is not used.
- **Seed noise:** the same data trained with another seed moved night recall by up to
  35 points, so one run cannot decide between two datasets. Candidates are now judged
  as the mean probability of three seeds (`atlas_training/ensemble.py`;
  `--classifier a.pt+b.pt+c.pt` in `tracks` and `bench`).

Track bench (Turkish videos), threshold 0.7, false / ambulance tracks raised:

| Classifier (3 seeds) | day | night | ibb-s258 day, gated: alarms / real / false |
| --- | --- | --- | --- |
| v5p | 0.011 / 0.667 | 0.014 / 0.551 | 3 / 3 / 0 |
| **v5u (chosen)** | **0.000 / 0.646** | **0.005 / 0.510** | 3 / 3 / 0 |

v5u lowers false alarms on both benches; its recall is 2–4 points lower, which is
within the noise (night difference −0.041, 95 % interval [−0.102, 0]). v5u was chosen
because precision and NFR-05 are the targets not yet met. The three ibb-s258 alarms
are the two passages of a white Turkish ambulance (one passage split in two spans).
Held-out test2–test8 with v5u + gate: scored once, see 6.6.

### 6.6 Held-out test2–test8 with v5u + gate (08.12.2026)
The chosen system (v5u, mean of three seeds, livery gate, rule unchanged: `place`, mean
p >= 0.7 over >= 5 frames) was run once on all held-out sets
(`runs/eval/tracks/run_heldout_v5uEg_*.sh`). Every alarm outside the labels was looked at
(`eval_labels/s69_alarm_review.csv`, 08.12 rows); 13 of them were real ambulances the
labels had missed and were added to the audited labels (`test*/labels_audited.json`;
test8 now has one too, built from the 06.12 and 08.12 checks). v5g was scored again on
the same audited labels, so both rows below use the same labels.

| Held-out test2–test8, audited (139 ambulance videos, 51 without) | v5u + gate | v5g | Target |
| --- | --- | --- | --- |
| Ambulance videos found (recall) | 123/139 = **88.5 %** [82, 93] | 131/139 = **94.2 %** [89, 97] | >= 90 % |
| Alarms on an ambulance (precision) | 307/330 = **93.0 %** [90, 95] | 328/403 = **81.4 %** [77, 85] | >= 90 % |
| Ambulance-free videos with an alarm | 3/51 | 15/51 | |

- v5u + gate meets the precision target and misses recall by 1.5 points; v5g is the
  other way round. Neither system meets both targets on the held-out sets.
- Of the 8 videos v5g found and v5u missed in test2–test7, v5u saw the ambulance in most
  of them but its track mean stayed below 0.7 (0.33–0.59): the three-seed mean gives
  lower probabilities than v5g, and 0.7 was chosen for v5g. The gate was not the cause
  (it only sets p to 0 on yellow crops).
- On the hard test8 (motorbike and car cameras, police checks, beacon cars) v5u found
  8/8 ambulance videos with 3 false spans, v5g 7/8 with 25.
- The threshold is **not** changed on these results (that would tune on the test sets).
  On the development track bench, lowering v5u's threshold to 0.5 gives back v5g's
  trade-off (day false / ambulance tracks 0.011 / 0.75, same as v5g at 0.7), and simple
  combinations (mean, AND, OR of v5g and v5u) moved recall by a few points within the
  noise; OR at 0.7 raised day and night recall by 6 and 4 points at v5g's false-alarm
  level and is a candidate. A threshold or combination is chosen on development data
  only and must then be scored once on a new held-out set (test9, hospital camera).
- v5w (v5u data, 15 epochs, dropout 0.2, cosine learning rate, against the rising
  validation loss) was not better on the bench (day 0.016 / 0.60 vs 0.000 / 0.69, night
  0.005 / 0.55 vs 0.010 / 0.53, one seed each) and is not adopted. The validation loss
  still rose in the last epochs; more varied Turkish data, not training settings, is the
  next step.

### 6.7 Held-out test9: İBB hospital-road camera at night (09.12.2026)
test9 (`eval_labels/test9/PROTOCOL.md`) is 93 night clips (2.61 h) of İBB camera ibb-s552,
labelled by eye before any model ran (5 ambulance passages, all with a flashing roof
beacon). v5x (v5u + 16 ambulance and 252 negative crops mined at ibb-s713, three seeds)
was not better than v5u on the development benches (day ambulance tracks 0.60 vs 0.65,
night 0.51 vs 0.51, night false-alarm tracks 0.010 vs 0.005; `runs/eval/bench_v5x*.json`),
so only v5u + gate was scored, once, at the pre-registered thresholds
(`runs/eval/tracks/run_test9.sh`, `runs/eval/report_test9_v5uEg.json`):

| test9, v5u + gate | Threshold 0.7 (chosen rule) | Threshold 0.6 (dev candidate) |
| --- | --- | --- |
| Ambulance passages found | 0/5 [0, 43] | 0/5 [0, 43] |
| Alarms | 0 | 0 |
| Clips without an ambulance with an alarm | 0/88 | 0/88 |

- No alarm in 2.61 h, so there is nothing to audit; 0 false alarms in 2.61 h has a 95 %
  upper bound of 1.15 per hour, far above the NFR-05 target, so it does not show NFR-05.
- **Why every passage was missed** (diagnosis after scoring; nothing is tuned on it): the
  classifier gives these tracks a mean p of 0.000–0.12 (gate: no crop zeroed). The crops
  show a blurred box lit orange by sodium lights, headlights and a blue or red beacon; the
  white body and red strips that the classifier relies on are not visible. On this camera
  at night an ambulance is told apart only by its beacon, and a beacon alone does not tell
  an ambulance from a police car.
- So the system as built does **not** detect ambulances on a distant night CCTV view like
  ibb-s552. It is a livery classifier: it needs the vehicle body to be visible (day,
  lit streets, closer cameras; held-out test2–test8, 88.5 % recall). With 5 passages
  test9 is small, but 0/5 at both thresholds is a clear result, not noise.

## 7. False alarms (NFR-05)
Chosen rule, applied once to 5 h of the İzmir square camera (2.5 h day, 2.5 h night),
which was never used for training or for choosing the rule:

Every alarm was looked at (`eval_labels/fa/alarm_review.csv`, `atlas_training.report --reviewed`).
The recording was assumed to be ambulance-free, but an ambulance crosses the square in
the daytime part (around minutes 119–127), so some alarms are correct detections:

| Classifier | Alarm spans | On a real ambulance | False (events) | False per hour | 95 % upper bound |
| --- | --- | --- | --- | --- | --- |
| v5g (final) | 5 | 3 | 2 (1: a small blue light at night, flickering) | 0.40 | 1.26 |
| v5e (previous), same rule | 4 | 1 | 3 (2: a white panel van, a city bus) | 0.60 | 1.55 |

Target: <= 1 per camera per 8 h (0.125/h). v5g is about 3 times above it (0.2/h if the
two spans of the same light count as one event); 5 h is too short to show that the
target is met, which would need about 24 h with no false alarm (rule of three). v5g also
found the ambulance at minute 119.5 that v5e missed.

Longer recordings (S4PT-69): two İBB cameras (ibb-s269, ibb-s258) were recorded
blurred from 05.12.2026 until 06.12.2026 15:14 (stopped by hand). From 14:20 the GPU blur detector failed on both cameras (CUDA error) and returned no boxes, so those clips (24 clips, 1.0 h, unblurred) were never used and were deleted on 11.12.2026: about 14.0 h of usable clips;
with the 5 h above that is about 19 h of camera video. These İBB recordings have
**not** yet been run through v5g or checked by eye, so the false-alarm rate above is
still from the 5 h only. Two cameras added together are not 24 h of one camera running. Most of the drop from the earlier
rule (v5e, mean >= 0.5: 10 alarms in the 2.5 h of daytime alone) comes from the higher
threshold and the place memory.

**ibb-s258, 134 untouched clips (5.73 h, 05.12 afternoon to night and 06.12 morning), v5u
+ gate, scored once on 09.12.2026** (`runs/eval/run_v5uE_s258rest.sh`; every alarm looked
at, `eval_labels/fa/s258rest_alarm_review.csv`; a few clips cut short by the recorder
could not be read):

| | Alarm spans | On a real ambulance | False or unclear | False per hour | 95 % upper bound |
| --- | --- | --- | --- | --- | --- |
| As scored (place memory per 5-min clip) | 89 | 12 | 77 | 13.4 | 16.3 |

- 70 of the 77 come from one object: a white panel van (no red strips) parked in front
  of a shop whose blue light falls on it, alarmed again in every clip from dusk on. The
  rest are 2 cars (a red car, a yellow taxi at night, where the daylight-only gate does
  not act) and 5 small far white vehicles whose type cannot be seen.
- The place memory (`place` rule, 30 min) restarts with every clip. On a camera that
  runs without breaks the parked van would alarm once per 30 min: 9 times instead of 70,
  so about 16 false alarms in 5.73 h, **2.8 per hour, still about 20 times the NFR-05
  target** (0.125/h).
- The 12 true alarms are 10 ambulance passages (day and night), so the system does find
  Turkish ambulances on this camera; NFR-05 is the open problem: a white van under blue
  light looks like an ambulance with its beacon on.

## 8. Gap to the targets and limits
Held-out test2–test8, audited (139 ambulance videos, 51 without; Section 6.6):

| | v5u + gate (chosen since 07.12) | v5g (before) | Target |
| --- | --- | --- | --- |
| NFR-04 recall | 123/139 = 88.5 % [82, 93] | 131/139 = 94.2 % [89, 97] | >= 90 % |
| NFR-04 precision | 307/330 = 93.0 % [90, 95] | 328/403 = 81.4 % [77, 85] | >= 90 % |

- Neither system meets both NFR-04 targets on the held-out sets: v5u + gate misses
  recall by 1.5 points, v5g misses precision by 9 points. The interval of v5u's recall
  includes 90 %. A lower threshold for v5u (0.6) was chosen on development data only
  (RESEARCH.md) and scored once on test9 (6.7): 0/5 night passages at 0.6 and 0.7, so
  the threshold was not the limit there; the night camera view was.
- Missed ambulance videos of v5u (16): 9 clear but low-scored tracks (frontal views,
  overturned ambulances, night with beacons, a private ambulance with blue strips),
  5 tracks shorter than 5 crops, 2 without a detector box.
- NFR-05: 0.4 false alarms per hour on the İzmir camera with v5g (target 0.125/h); on
  the İBB cameras v5g was far worse (yellow taxis, about 38/h daytime). v5u + gate: 0
  false alarms on the daytime ibb-s258 clips and on 0.88 h of Sarıyer, but on the 134
  untouched ibb-s258 clips (5.73 h) 77 false or unclear alarms, about 2.8 per hour even
  with the place memory carried across clips, mostly one white van parked under a blue
  shop light (Section 7). **NFR-05 is not met.**
- Night recall stays the weakest point (bench 0.51–0.59 for every model and
  combination tried): Turkish night ambulance data is being recorded at two İBB
  hospital cameras (ibb-s713 for training, ibb-s552 kept for test9).
- Small ambulances (< ~64 px wide) are rarely recognised (2 of 24 on the test frames);
  the low-resolution İZUM stream (~5 fps, 240x180) is in this range (S4PT-50 measurement).
  Training with low-resolution copies, a larger crop or a larger classifier did not help
  on the held-out sets (Section 9.1). On the S4PT-51 recordings this low-resolution stream
  repeated the same picture 99–100 % of the time; the high-resolution stream did not.
- Night scenes with strong glare: the vehicle detector sometimes gives no box.
- Test labels were checked only where a model alarmed (Section 6), so missed passages
  outside the labels stay unknown.
- FR-07 (beacon state) not covered; method notes in RESEARCH.md.

## 9. Experiments after the choice (none adopted)
Measured on the development set, Sarıyer and a fixed hard-track benchmark
(`atlas_training.bench`: 48 ambulance and 188 other tracks from development videos only,
checked by eye, paired bootstrap). Details in RESEARCH.md.

| Change | Result | Decision |
| --- | --- | --- |
| v5j: 25 more Turkish videos (510 ambulance, 64 negative crops), two seeds | recall crops 0.884 vs 0.886 for v5g's second seed; the first run's drop was run-to-run noise | not better, v5g stays |
| Short confident tracks (>= 3 frames at mean >= 0.9 also alarm) | benchmark tracks 39 → 45 of 48, but development passages 14/16 unchanged and +1 false span | rejected |
| Ensemble of 2 or 4 classifiers | fewer false-positive crops, fewer ambulance tracks over 0.7 | rejected |
| Mirror test-time augmentation | benchmark promising (not significant); development 13/16 vs 14/16 | rejected |
| Public van negatives (v5i), DINOv2 linear probe, synthetic night | lower recall | rejected |

Lessons: one training run per data change is not enough (two runs of the same data
differ by ±2 alarms), and a rule change is judged on passages, not on tracks.

### 9.1 Small ambulances and time to alarm (S4PT-67, 12.12.2026; not adopted)
No change to the final system (v5u, Section 5); the experiments compare with v5g as the
task asks. The low-resolution İZUM stream is about 240x180 at about 5 fps (S4PT-50), so
ambulances there are small and blurred. `--degrade-width 240` of
`atlas_training.tracks` and `atlas_training.diagnose` shrinks every frame to 240 px wide
and scales it back up, to simulate the resolution of this stream on the existing videos. Three changes were
tried against v5g (the S4PT-52 classifier the task compares with), each with two training
seeds, chosen on the development set (9 videos, 16 passages), the Sarıyer camera (0.88 h,
no ambulance) and the hard-track benchmark only:

- A: larger crop, v5g at 320 px instead of 224 px (inference only: the training crops
  are stored at 224 px, so a 320 px retrain would learn from enlarged crops);
- B: larger classifier, YOLO11m-cls on the v5g crops;
- C: low-resolution training data, v5g crops plus 20 162 copies shrunk to 16–64 px and
  scaled back (`atlas_training.lowres --min-px 16 --max-px 64`), YOLO11s-cls.

v5g run again on this machine finds 13/16 development passages, not 14/16: one passage
(42 s in CnPH_c3RuG0) is held back by the place memory at radius 0.5 by a small
difference in position; the classifier scores are the same. All numbers below come from
the same machine.

| Development / Sarıyer | passages full | false spans full | passages 240 px | false spans 240 px | Sarıyer alarms full / 240 px |
| --- | --- | --- | --- | --- | --- |
| v5g | 13/16 | 13 | 10/16 | 15 | 0 / 1 |
| A (v5g at 320 px) | 11/16 | 6 | 11/16 | 9 | – |
| B seed 42 / 7 | 12/16 / 12/16 | 5 / 4 | 11/16 / 11/16 | 10 / 10 | – |
| C seed 42 / 7 | 13/16 / 13/16 | 6 / 13 | 11/16 / 12/16 | 17 / 17 | 5 / 0, 1 / 2 |
| C, both seeds averaged | 13/16 | 7 | 11/16 | 16 | 0 / 0 |

On the development frames at 240 px, ambulances 64–100 px wide that get a vehicle box
and p >= 0.5: v5g 11/21, C 13/21 and 17/21, B 4/21 and 6/21, A 5/21; 40–64 px wide:
2–4 of 24 for every model. On the benchmark (full-resolution crops, so it does not test
the low-resolution case) no candidate beat v5g (recall of ambulance tracks 0.79 for v5g,
0.64–0.75 for the others, 28 ambulance and 123 other tracks; only B seed 7 is lower with
an interval that excludes 0).

A and B lose development passages at full resolution and were dropped. Each C seed alone
raises Sarıyer false alarms at full resolution; their average does not, keeps 13/16 at
full resolution and finds 11/16 instead of 10/16 at 240 px, so it was chosen and applied
once to the held-out sets, with v5g run the same way.

| Held-out (test2 + test3, audited labels) | v5g full | C avg full | v5g 240 px | C avg 240 px |
| --- | --- | --- | --- | --- |
| Ambulance videos found | 32/34 | 31/34 | 30/34 | 30/34 |
| Passages found | 52/70 | 53/70 | 51/70 | 51/70 |
| Alarms on an ambulance | 52/61 | 53/62 | 51/60 | 51/57 |
| Ambulance-free videos with an alarm | 5/15 | 2/15 | 3/15 | 2/15 |
| Time to alarm, median / p90 / max | 0.36 / 6.5 / 21.9 s | 0.88 / 8.9 / 21.9 s | 0.44 / 5.9 / 25.9 s | 0.32 / 6.6 / 44.6 s |
| İzmir day (2.5 h), alarms after the eye check | 3, all real ambulances | 2: a city bus (false) and one unchecked; the 3 ambulances missed | – | – |

**Decision: not adopted; no change to the final system (v5u).** Compared with v5g on test2 and test3, the averaged C model trades one ambulance
video for fewer alarms on ambulance-free videos, all within the intervals, and it does
not find more passages at 240 px (51/70 for both), so the development gain did not
hold. On the real İzmir camera it misses the three ambulances v5g found and raises a
known false alarm. İzmir night was not run (stopped to finish the task). The averaged
model would also run two classifiers per crop (about 7 ms more per frame on the RTX 4070
of Section 10, estimated, not measured).

Time to alarm (from the first labelled frame of a passage to the first alarm in it,
`atlas_training.report`): with v5g on test2 + test3, median 0.36 s, 90 % of found
passages within 6.5 s, longest 21.9 s; the per-video list is printed by the report.
Slow passages are far or partly hidden ambulances that need several frames before the
track's mean passes 0.7.

Small ambulances remain the limit on the İZUM stream: at 240 px only about 1 in 8 ambulances
40–64 px wide is recognised.

**İZUM picture freezes (measured for the review, 13.12.2026).** On the S4PT-51 recordings
(izum-001 and izum-002, 29.11 night and 30.11 day; blurred clips, only change counts
kept), one sample per second, a sample counts as unchanged when the 64x48 grey picture
differs from the previous one by less than 1 grey level on average:

| İZUM stream | Sampled | Unchanged samples | Longest unchanged | Frames received |
| --- | --- | --- | --- | --- |
| Low resolution (240x180 izum-001, 240x135 izum-002) | 137 min | 99–100 % | 300 s (a whole clip) | 3.5–7.1 /s |
| High resolution (704x576 izum-001, 800x480 izum-002) | 121 min | 0–4 % | 5 s | 3.3–4.8 /s |

Frames keep arriving at about 5 per second (as S4PT-50 measured), but on the low-resolution
stream they repeat the same picture: it changed about 19 times per hour, so a passing
ambulance is most likely not seen at all. The earlier note of "about 30 s" (S4PT-51) understated
this. Two days of recordings are not enough to say how often the cameras send the
low-resolution stream; for the İzmir pilot the high-resolution stream has to be used,
and the stream size should be checked at run time. The detector has not been run on the
izum-001/002 clips yet (they were used in S4PT-61); that is the
follow-up test in Sprint 6.

## 10. Processing speed
RTX 4070 Laptop, 1080p night traffic video, about 10 vehicles per frame: 23 ms per frame
(reading 1.9, vehicle detector and tracker 12.9, crop 1.4, classifier 6.8), about 44
frames/s for one stream (NFR-02: >= 5 per stream). The decision needs >= 5 frames read
at 12.5/s, so a clearly visible ambulance is confirmed about 0.4–1 s after it appears;
far or partly hidden ambulances take longer (on test2 + test3 with v5g: median 0.36 s,
p90 6.5 s, longest 21.9 s; Section 9.1). Sending the notification is outside this task.

## 11. Reproduce
Commands, configuration files (dataset versions, seeds) and every tool are in README.md.
Training curves and confusion matrices are written by Ultralytics to
`runs/cls/<name>/` (results.png, confusion_matrix*.png). Weights, datasets and video are
kept outside Git (`D:/code/atlas-data` on the author's machine).

## 12. Licences
Public datasets CC BY 4.0 with attribution (README.md, "Data and licences"); YouTube
clips local only, never published; Ultralytics YOLO11 and the trained weights AGPL-3.0;
DINOv2 Apache-2.0 (leakage check only). The repository has no licence file yet; the team
decides before trained weights are used in the service.
