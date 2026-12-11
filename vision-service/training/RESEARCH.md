# Ambulance detection: research notes and decisions (S4PT-52)

What the literature and our own measurements say, and what we do because of it. Numbers
from papers are the papers' own; numbers marked *ours* were measured on our test set
(`configs/ambulance_v5.yaml`, Turkish test videos: 9 clips, 159 ambulance boxes).

## The finding that sets the direction

*Ours (21.11.2026):* a COCO detector (yolo11s, car/bus/truck) boxes 129 of 148 Turkish
test ambulances at IoU 0.5; the one-stage ambulance detector v3 finds 52. On the
Adiyaman clip it is 28/28 against 0/28, with ambulances about 103 px wide. The problem
is recognising the vehicle as an ambulance, not finding it, and not resolution (v3 at
960 or 1280 px does not help).

## Decisions

| Problem | What the sources say | Decision | Status |
| --- | --- | --- | --- |
| Recognition | Detector + classifier on the vehicle crop (Akdag et al., VEHITS 2022: ViT on crops, 99.4% accuracy on near views; Fan et al. 2022, Aurora) | Two-stage: COCO vehicles, then a crop classifier (`crops.py`, `twostage.py`), fused with v3 (`twostage.fuse`) | *Ours:* Turkish P 0.75 / R 0.54 against v3 0.78 / 0.33 |
| Single-frame doubt, occlusion | Classification improves when per-frame scores along a track are accumulated (Bebis et al.); ByteTrack keeps occluded objects with low-score boxes, 30-frame buffer (Zhang et al., ECCV 2022); smoothing over a 25-frame buffer with a 30-50% threshold raised precision ~10% for -0.5% recall (Fan et al.) | Track vehicles, decide per track; alarm per passage (`events.py`) | Next |
| NFR-04 is clip level | Acceptance criteria page: precision and recall >= 90% at clip level (O2) | Report clip level as the NFR-04 number, frame level separately | Next |
| Frontal view | Viewpoint information cut fine-grained error by 26% (BoxCars, CVPR 2016) | More frontal ambulance crops; rely on track-level decision | Planned |
| Very small or low-resolution vehicles | ~93% vehicle classification on 100x100 px crops (Tas et al., Sensors 2022); no reliable results found below 32x32; training on high- and low-resolution images together beat super-resolution (59.3% vs 50.8%, arXiv 1605.06695) | Train the classifier also on downscaled crops; report recall by box width and a minimum size as a camera requirement | Planned |
| Synthetic far ambulances | Copy-paste helps small objects (AP-small 0.167 -> 0.179, Kisantal 2019) if pastes do not overlap and originals are kept; no-blend pasting worst (Dwibedi 2017) | Low priority: our misses are not size misses | Deferred |
| Beacon state (FR-07) | ABLDataset: 3,049 images, active blue light, RT-DETR variant P 0.89 / R 0.86; small light found 98% at 30 m by day, 63% at 40 m, 93% at 50 m by night; no temporal rule, no licence. Fan et al. (arXiv 2212.13696): per-frame "bulb on" CNN on the vehicle crop, track vote over the last 25 outputs (>= 6 frames, > 30-50 % positive) | Per-frame lit beacon on the emergency-vehicle crop, decided by a vote on the track (S4PT-68) | S4PT-68; ABLDataset not used (no licence) |
| False alarms per hour (NFR-05) | Rare events: even a small false-positive rate gives many false alerts; measure false alarms per hour (Bosch, IPVM) | Measure after tracking on >= 10 h of footage without ambulances (we have about 1 h) | Planned |
| New cameras (pilot) | Fixed-camera adaptation with the detector's own labels plus tracking (CVPR 2023); plain self-training can collapse on noisy labels | Measure pilot cameras separately first; adapt only with track-confirmed labels | SE 4920 |
| Night | Labelled night data is the main lever; classical enhancement distorts colours | More labelled night frames, no enhancement step | Ongoing |

## Round 3 (21.11.2026, evening): how to build the next steps

| Topic | What the sources say | What we do |
| --- | --- | --- |
| Linking detections over time | Seq-NMS: link boxes in neighbouring frames at IoU > 0.5, rescore the linked sequence with the **average** score (better than max: 51.5 vs 50.1 mAP); +5 to +7 mAP on ImageNet VID, largest gains for occluded, blurred and extreme-scale objects; fails when similar objects are close (identity switch) and can add false positives (Han et al. 2016). Tubelet rescoring pools classifier scores along a track (Kang et al. 2018) | Track-level decision = **mean** of p(ambulance) over the track's frames, not the max; needs a minimum track length so one confident frame cannot raise an alarm |
| Crop size | Zero-shot CLIP-type accuracy falls from ~70% at 224 px to ~63-65% at 64 px, ~47-54% at 32 px, ~23-28% at 16 px; the drop starts near 64 px and is steep below 32 px; ViTs more robust than CNNs; fine-tuning lowers robustness (LR0.FM, ICLR 2025). Upscaling adds pixels, not detail | Report classifier results by crop width (< 40, 40-64, 64-100, > 100 px); train with crops downscaled to 30-100 px and upscaled back; below ~40 px a single-frame decision is not trusted |
| Mixed-resolution training | Half low-resolution images per batch improved recognition at all resolutions (Knoche and Hormann); training on full and downsampled images together kept accuracy at 64x64 (SpliceMix); train/test resolution mismatch matters (Touvron et al. 2019) | Classifier training set gets a low-resolution copy of every crop (about 50%) |
| Combining scores | Scores of different models are not comparable; calibrate each on held-out data (temperature scaling, a shift on logits may be needed) before fusing; temperature scaling keeps ranking (ProbEn, Chen et al. 2022) | Fit a temperature for the classifier on val crops before the fusion threshold is chosen; choose thresholds on val, report on test |
| Confusable classes | Attention models use few parts; a loss focused on the confusable classes helps (arXiv 1912.06842); errors concentrate on structurally similar classes (vans) | Keep the hardest negatives (white vans, minibuses) at a fixed share of each training batch |
| Clip/event-level scoring | Frame metrics hide event-level failure: models with > 61% frame AUC reached < 10% event precision (arXiv 2604.09327); event matching by temporal overlap, reward early detection (LaAP) | NFR-04 reported per clip with a fixed rule (an alarm inside the labelled passage, +/- 1 s), plus time to first alarm |

## Clip-level results, first run (21.11.2026)

Two-stage system with ByteTrack, decision = mean p(ambulance) over the track, 9 Turkish
test videos (7 with ambulances, 2 MOBESE compilations without). Passages = labelled
ambulance frames of one shot (shot cuts by HSV histogram correlation).

| Setting | Passages found | Videos with ambulance found | Videos without ambulance with an alarm |
| --- | --- | --- | --- |
| min 5 frames, mean >= 0.5 (fixed before looking at test) | 12/16 | 6/7 | 0/2 |
| min 5 frames, mean >= 0.8 | 9/16 | 5/7 | 0/2 |

- Fusing v3 into the track scores changed nothing at clip level.
- Alarm spans outside labelled passages in videos with ambulances were checked by eye:
  nearly all show real ambulances in frames that are not labelled (labels are one frame
  per second, and frames between labelled empty frames are not all empty). So false
  alarms are counted only on videos checked to have no ambulance; 3.7 min is far too
  little for NFR-05 and more ambulance-free footage is needed.
- Missed passages: Sivas (534 px video, ambulance tiny and overturned), Usak 21 s
  (blurred, behind a car), Kutahya 27 s (overturned ambulance seen from below),
  a one-frame passage in the night crash. Hard or borderline cases.
- Thresholds: 5 frames and 0.5 were fixed in advance; the other settings are a
  sensitivity check only, not a choice made on test.

## Classifier calibration and threshold (21.11.2026)

`calibrate.py` on the val crops of `crops_v5e` (3,465 crops, 385 ambulances), classifier
trained with low-resolution copies:

- The classifier is already well calibrated: temperature 1.47, expected calibration
  error 0.010 before and 0.006 after. Temperature scaling is not needed in the pipeline.
- Crop level on val: threshold 0.5 gives precision 0.94 / recall 0.85, 0.6 gives
  0.96 / 0.83. The difference is small, so the track threshold stays at the 0.5 fixed in
  advance; 0.6 is reported only as a sensitivity check.
- Gap found: 363 of the 385 val ambulances are wider than 100 px (mostly foreign
  street-level images), so val says almost nothing about small or far ambulances.
  Size-dependent results must come from the Turkish test videos.

## Where the two-stage system still misses (Turkish test frames, classifier v5e, p >= 0.5)

Recall by ambulance width: 40-64 px 2/24, 64-100 px 12/21, 100-200 px 23/50, > 200 px
36/64. So below ~64 px it fails, but above that recall stays near 0.5 whatever the size:
size is not the main cause. Of the 55 missed ambulances wider than 100 px, 19 have no
COCO vehicle box and 36 have a box with a low classifier score. Looked at by eye:

1. Head-on, moving ambulance (Ankara): clearly an ambulance with the red crescent, scored
   0.00-0.27. The training crops have few frontal Turkish ambulances.
2. Night scenes with blue/red glare: the COCO detector gives no box at all ("no box").
3. Overturned or crashed ambulances (Kutahya, night crash), and one carried on a tow
   truck: low scores or boxes that do not match. These are not ambulances on duty that
   drivers must give way to; whether they belong in the FR-06 test is a scope question.
   Results are reported both with and without them, never by silently dropping them.

Next steps from this: more frontal Turkish ambulance crops (mined from training videos),
and for night glare, let the one-stage detector add boxes the COCO detector misses.

## Held-out test (test2) and the next round (22.11.2026)

New held-out set `D:/code/atlas-data/clips/test2`: 14 Turkish videos never used for
training or tuning, labelled as time intervals (`labels.json`): 8 with an ambulance,
6 without (MOBESE compilations, 23 min in all). Old 9 test videos become the
development set on which settings are chosen; test2 is scored once per model.

Classifier v5e, 12.5 frames/s read, fixed in advance (>= 5 frames, mean >= 0.5):
videos with an ambulance found 7/8 (87.5%, Wilson 95% interval 53-98%), passages 8/9,
ambulance-free videos with an alarm 1/6, 8 alarm spans outside passages in 32 min.
All 8 checked by eye: real false alarms (white minibuses and vans, a truck with red
advertising, red/blue lights at night, an emblem van); 7 of 8 last under 1.6 s.
Chosen on the development set: mean >= 0.6 (false alarm spans 5 -> 2 at equal recall).

Next round:
- Positives: 2,252 more Turkish ambulance crops from labelled ambulances followed along
  their tracks in the training videos (many frontal views), checked on a sample.
- Negatives: false alarms mined from the Sariyer recording (different camera).
- Frames read at 5 per second (NFR-02) instead of 12.5, so the track rule means the
  same time on every clip and long footage can be processed.
- False alarms per hour on 5 h of the Izmir square camera (2.5 h day, 2.5 h night),
  measurement only: this camera is never used for training.

## Frame rate (development set, classifier v5e, 22.11.2026)

| Reading | Frames read | Passages | Videos with ambulance | False alarm spans |
| --- | --- | --- | --- | --- |
| 12.5/s, >= 5 frames, mean >= 0.5 | ~8,800 | 11/16 | 6/7 | 5 |
| 5/s fixed (NFR-02 minimum), same rule | 3,263 | 10/16 | 5/7 | 5 |
| 5/s, 12.5/s for 3 s after a track scores >= 0.3 | 5,517 | 13/16 | 6/7 | 9 |

Reading only 5 frames per second loses ambulances (tracks break, fewer frames to vote).
Raising the rate while a candidate is in view, as NFR-02 already allows for cameras with
an emergency-vehicle candidate, recovers them at 37% fewer frames than 12.5/s, at the
cost of more short false alarms. The false alarms are what the next classifier targets.

## Track decision rule: mean vs sequential test (development set, v5e, adaptive rate)

| Rule | Passages | Videos with ambulance | False alarm spans |
| --- | --- | --- | --- |
| mean >= 0.5, >= 5 frames | 13/16 | 6/7 | 9 |
| mean >= 0.6, >= 5 frames | 11/16 | 5/7 | 4 |
| SPRT, evidence >= 3, per-frame log-odds clipped to +/- 2 | 12/16 | 6/7 | 5 |

The SPRT (Wald; multiple-look fusion, Koch et al. CVPR-W 2013) sums each frame's
log-odds, clipped so that one over-confident frame cannot decide and correlated frames
are not over-counted. It sits between the two mean thresholds: one passage less than
mean >= 0.5 for four false alarms less. With 16 passages a difference of one is within
noise, so the rule is chosen again with the next classifier, on this set only.

## False alarms on the İzmir square camera (classifier v5e, 22.11.2026)

2.5 h of daytime footage at 5 frames/s (45,001 frames), >= 5 frames, mean >= 0.5:
3 alarm spans, all checked by eye and all false (a distant white van, a parked white
van behind a tree next to a turquoise car). That is 1.2 per hour, 95 % upper bound
3.1 per hour; NFR-05 asks for at most 0.125 per hour (1 per 8 h). The spans are short
(0-4.4 s). Proving 0.125 per hour with zero alarms would need 24 h of footage (rule of
three), so NFR-05 cannot be shown with the footage we have even at zero alarms; the
report gives the measured rate and its bound.

## Classifier v5f rejected (22.11.2026)

v5f = v5e training set + 2,252 ambulance crops propagated along tracks + 48 Sariyer
negatives. Validation accuracy 97.4 % (v5e 97.7 %). On the ambulance-free MOBESE
compilation of the development set it raised 13 alarm spans at mean >= 0.5, v5e none;
the spans are white minibuses and vans. Likely cause: the tracker sometimes jumps from
the ambulance to a nearby white vehicle, so some propagated "ambulance" crops show vans;
a sample check (a few per cent wrong) was not strict enough, because those few crops
teach exactly the confusion we want to remove. v5e stays the classifier. A safer way to
propagate would keep only crops whose box stays close to the box interpolated between
two labelled frames; not done for this sprint.
Flip TTA with v5f: same passages, slightly fewer false alarms at mean >= 0.6 (11 vs 14);
not adopted with v5e because it was not measured there.

## Parked vehicles and a motion rule (22.11.2026)

Held-out test with the adaptive rate (chosen on the development set): videos with an
ambulance found 7/8, but ambulance-free videos with an alarm 3/6 (1/6 at a fixed
12.5 frames/s). The development set has only two ambulance-free videos, so it could not
show this. The Sariyer recording (53 min, a camera v5e never saw) is therefore used as
a false-alarm development set: 44 alarm spans at mean >= 0.5, nearly all on parked
vehicles (a yellow taxi, a white van, a red car) under blue shop lighting. The tracker
loses and finds them again, and every new track is a new alarm.

Rule tested next: a track can alarm only after its box centre has moved at least one
box width (`only_moving`). Drivers are alerted with the vehicle's speed and direction
(FR-08), so a parked vehicle is not one they must give way to. Caveat: several test
ambulances stand still at crash scenes; results are reported with and without the rule.
The frame-count rule is also replaced by a time rule (`alarm_from_tracks_time`), so a
faster read rate does not make the rule easier to meet.

### How others suppress alarms on things that do not move (search, 22.11.2026)

Read from abstracts, patent claims and summaries, not full re-implementations:

- **Background memory per fixed camera** (BEM, arXiv 2604.11714): keeps embeddings of the
  quasi-static background and suppresses detections that match it, without retraining.
  This fits our case well: the Sariyer alarms are the same parked vehicles in the same
  places. Our version would be a per-camera memory of classifier crops that alarmed
  while not moving; a new track that matches one closely (embedding distance, same
  place) is held back. Not built yet. It needs a few minutes of footage per camera and
  must be cleared when the scene changes.
- **Memory of false-positive regions** (patent US12430919) and **per-camera masks** over
  places that keep alarming (US12387480): the same idea in a simpler form. A mask is
  cheap but would also hide a real ambulance parked at the same spot.
- **Tracker feedback for stopped objects** (Senior, Tian, Lu, CCNY, AVSS 2010): without
  feedback a stopped object fades into the background and comes back as a new target,
  as our re-found tracks do. Their fix keeps the stopped object's identity. For us that
  means a longer track buffer or re-identification, so one parked taxi is one alarm and
  not twenty.
- **Hard negatives from recurring background** (SciTePress 2019, 73768): the recurring
  false detections of a camera are the best negatives for it. We did this with İzmir
  hard negatives; Sariyer stays unseen because it is the false-alarm development set.
- **Self-supervised scene adaptation** (CVPR 2023): fine-tunes per camera from tracker
  pseudo-labels. Too heavy for this sprint.

Order chosen: (1) motion rule, already built; (2) count parked-vehicle alarms once per
place (the tracker-feedback idea, without changing the detector); (3) per-camera memory
only if (1) and (2) are not enough. All three are judged on the development set and
Sariyer only, never on test2 or İzmir.

### Motion rule rejected; what separates false alarms (22.11.2026, evening)

- Motion rule on the development set: passages 13/16 → 8/16 (half a box width) and 3/16
  (one width). An approaching ambulance grows instead of moving sideways, and news
  cameras follow it. Rejected.
- Once per place (`alarm_once_per_place`): development set unchanged at 13/16 passages and
  6/7 clips, false spans 9 → 6. Sariyer (53 min): **44 → 8 alarm spans** with a 10-minute
  memory, **→ 5 with 30 minutes** (radius 0.5 box widths); the parked vehicles came back
  every 7-8 minutes. Radius 1.0 or 1.5 loses two development passages and gains nothing
  on Sariyer. Chosen: radius 0.5, window 30 min. The motion rule gets Sariyer to 0-1 but
  costs development recall (above), so it stays rejected.
- The development set cannot measure false alarms: most of its "false" alarming tracks
  score p = 1.00 for every frame (PGcW tracks 6, 7, 9; D7UW 360), so they are almost
  certainly real ambulances in unlabelled frames. Score statistics (median, share of
  frames above 0.5) do not separate real from false there.
- Sariyer (earlier run): 11 of 12 alarming tracks lie in one 5.5-minute window (parked
  vehicles under blue shop light), with mean 0.53-0.67 and never near 1.0.

### Flashing-light evidence

Right of way needs light and sound signals together (Geçiş Üstünlüğüne Sahip Araçlar
Hakkında Yönetmelik, from 2918 KTK art. 71), so a driver must give way only to an ambulance
with its beacon on. Shop light and red advertising are steady; a beacon flashes.
`atlas_training.lights` saves the lit red and blue share of each vehicle box per frame;
the rule `alarm_with_lights` lets a track that has flashed (range of either share within
1 s at least `min_flicker`) alarm at mean 0.5 and asks tracks that have not for a
stricter mean (0.7, 0.8, or a requirement at 1.01). Similar ideas: per-frame light
classification with a temporal smoother (Fan et al., Aurora, arXiv 2212.13696), matching
the flash frequency (US11341753 family), a cascade of colour, persistence and per-place
cooldown before an alarm (arXiv 2607.03131).
Thresholds: on labelled ambulance boxes, S >= 120 / V >= 200 found lit pixels in only
0-46 % of boxes per clip (beacon cores are nearly white in compressed video); S >= 80 /
V >= 160 is used. Open question for the team: making the light a requirement (strict
1.01) changes FR-06 scope from "ambulance" to "ambulance on duty", so it is reported
but not chosen without the team. Decision (Eren, 22.11.2026): light lowers the bar, it is not
required; only strict 0.7 / 0.8 can be chosen, 1.01 is reported for reference.

Development set with light fractions (l_dev, v5e): a flashing track is seen in 14/16
passages at min_flicker 0.003, 12/16 at 0.01, 11/16 at 0.03. Light rule with strict 0.7
or 0.8 keeps 13/16 passages and 6/7 clips only at 0.003; at 0.01 or 0.03 it loses 1-2
passages. Light as a requirement (1.01): 12/16, 9/16, 6/16, which supports the decision
not to require it. Whether 0.003 is above the flicker that compression and box jitter
give a parked vehicle is decided on Sariyer.

Next if these are not enough: hard negatives of Turkish white minibuses and panel vans
from new footage (not İzmir or Sariyer, which stay for measuring), as the site-negative
mining in the vehicle-detection literature (e.g. US8971581).

## Small and night ambulances; classifier v5g (23.11.2026)

Diagnosis (`atlas_training.diagnose`, development frames, v5e): for each labelled ambulance,
is it boxed by the COCO detector, and what does the classifier say on its crop?

| group | n | boxed (960 px) | p >= 0.5 on the labelled crop |
| --- | --- | --- | --- |
| width 40-64 px | 24 | 16 | 6 |
| width 64-100 px | 21 | 21 | 12 |
| night | 33 | 27 | 21 |
| all | 166 | 146 | 95 |

The classifier, not the detector, loses small and night ambulances. A 1280 px detector
input boxes fewer (142), and a lower detector confidence (0.03, 0.01) adds 2 night boxes
but no more correct ones. Only ~3 % of v5e's ambulance crops are dark.

Fix: more real Turkish ambulance crops, mined along vehicle tracks and checked by eye
(`atlas_training.trackmine`, `sheets`, `buildmined`). Jin et al. (ECCV 2018): the frames a
tracked object is missed in are the most useful new examples. 54 new Turkish clips
(`clips/tr3`, local only), searched for night, head-on and top-down views; never used for
testing. Every candidate track was looked at and marked ambulance / other / skip, with a
time range where the track jumped to another vehicle (211 ambulance tracks, 40 of them at
night; 144 other; 124 skipped: studio graphics, picture-in-picture, mixed crops, a foreign
livery). Then every low-scoring positive crop and every negative crop was checked tile by
tile (1,253 crops) and 123 were dropped. Dropped on purpose: night crops that show only
two headlights (they would teach "any car at night"), and plain white vans seen from above
with no visible marking (they would teach the white-van false alarm).
Up to 8 crops per track (half the lowest-scoring, half spread), each with a degraded
low-resolution copy for small ambulances. Ratio ambulance:other kept near 1:3 (v5e
1:5.9) so the classifier is not pushed towards saying "ambulance".
v5h: v5g plus synthetic night copies of 30 % of the ambulance crops (`atlas_training.night`:
gamma, cool cast, noise). Published evidence is for learned day-to-night translation
(Lin et al., IEEE T-ITS 2021; Yang et al., arXiv 2412.16478), not for gamma and noise, so
v5h is kept only if it beats v5g on the night frames of the development set.

Result on the development frames (ambulances boxed by the detector and p >= 0.5):

| group | v5e | v5g | v5h |
| --- | --- | --- | --- |
| all (166) | 81 | **104** | 100 |
| night (33) | 17 | **20** | 16 |
| width 64-100 px (21) | 12 | **18** | 19 |
| width 40-64 px (24) | 5 | **6** | 6 |

v5h (synthetic night copies) is rejected: worse at night than v5g. Real night crops help,
gamma-and-noise copies do not. The smallest ambulances hardly improve: only 16 of 24 are
boxed by the detector, and at 40-64 px there is little left to see. v5g goes on to the
clip-level runs on the development set and Sariyer (false alarms).

Clip level, v5g (development set and Sariyer only; chosen before test2 and İzmir):

| rule | dev passages | dev clips | dev ambulance-free clips with alarm | Sariyer alarms (53 min) |
| --- | --- | --- | --- | --- |
| v5e mean 0.5 | 13/16 | 6/7 | 0/2 | 44 |
| v5e once per place 0.5 | 13/16 | 6/7 | 0/2 | 5 |
| v5g mean 0.5 | 14/16 | 6/7 | 1/2 | 12 |
| v5g mean 0.6 | 14/16 | 6/7 | 0/2 | 1 |
| **v5g mean 0.7** | **14/16** | **6/7** | **0/2** | **0** |

v5g scores real ambulances higher, so a stricter threshold costs no development passage
and removes the parked vehicles. Most of v5g's "false" development spans at 0.5 are real
ambulances in unlabelled frames (CnPH crash scene, PGcW, D7UW, checked on the frames);
the real ones are an overturned white van (6E7c, Çorum MOBESE) and a bus (QiYl).
**Chosen: v5g, mean >= 0.7 over >= 5 frames, once per place (radius 0.5, 30 min).**
At 0.7 the place rule changes nothing here; it is kept for parked vehicles on other cameras.
Caveat: 0 alarms in 0.88 h only bounds the rate at 3.4/h (rule of three).

**Held-out test2, applied once (23.11.2026, v5g, mean >= 0.7, once per place):** passages
7/9, videos with an ambulance 7/8 (Wilson 53-98 %), ambulance-free videos with an alarm
3/6, false spans 7. Same as v5e (7/8, 3/6; 4 false spans with once per place). The gain on
the development set and Sariyer did not carry over to test2; with 8 + 6 videos the
difference is within noise either way. Reported as is, not re-tuned on test2.
(Reference only, not chosen: v5g at mean 0.5 finds 8/8 with 4/6.) İzmir day and night
with v5g were stopped (23.11, 17:50) and are still to run.

False alarms on İzmir day with the adaptive read rate (light run, v5e): 10 in 2.5 h
(4.0/h) with the frame rule, 9 with once per place; the fixed 5 frames/s run had 3. These
are moving vehicles, so the place rule cannot help; the cause is probably that reading at
12.5 frames/s around a candidate makes 5 frames easy to reach (to be checked on Sariyer,
not on İzmir). The classifier is the real fix, hence v5g.

## Held-out results and an alarm audit (23.11.2026, evening)

Chosen rule (v5g, mean >= 0.7 over >= 5 frames, once per place in 30 min), applied once
with `atlas_training.report` to test3 (35 videos), and v5e with the same rule as the
comparison:

| test3, labels as made | v5g | v5e |
| --- | --- | --- |
| Ambulance videos found | 24/25 | 22/25 |
| Passages found | 40/55 | 33/55 |
| Alarms on a labelled passage | 40/64 | 33/39 |
| Ambulance-free videos with an alarm | 3/10 | 1/10 |

Every alarm span outside the labels was then looked at, for both classifiers (crops along
the track and full frames). The one-second sheets had missed real ambulances: a parked
ambulance (qreCPCILYU0 56–63 s), one behind police officers and one just before a
labelled passage (xUgTyUAh3jg), and one entering a Sakarya KGYS camera at the frame edge
in a video labelled ambulance-free (ZwRF38P5K8c 38–41 s). These became positive; a night
van with a blue beacon right after an ambulance scene (S6AxT_6hQ0w 58–90 s, 12 of v5g's
spans) could not be told apart from a gendarmerie van and became ignore. The audited
copy is `clips/test3/labels_audited.json`, scored with `report --intervals`. test2's
alarms outside the labels were all false (fire-engine detail, advertising truck, a
monument, a red lorry, an overturned car in a caption, a van at night), so its labels
stand. Caveat: only alarms can be audited, so the audit can add found passages but never
missed ones; both label sets are reported.

| test2 + test3 (49 videos), audited | v5g | v5e |
| --- | --- | --- |
| Ambulance videos found | 32/34 (94 %, 81–98) | 29/34 (85 %, 70–94) |
| Passages found | 51/68 | 42/68 |
| Alarms that are real | 51/61 (84 %, 72–91) | 42/45 (93 %, 82–98) |
| Ambulance-free videos with an alarm | 5/15 | 2/15 |

v5g trades precision for recall against v5e on held-out data, while it was better on both
on the development set; the choice stays v5g (chosen before these numbers) and the gap is
reported. What the remaining false alarms are says where to work: white and red vans and
trucks, a fire engine, a red and white monument, lights at night.

İzmir (5 h, never used for training or tuning) had an ambulance after all: it crosses
the square around minutes 119–127 of the day recording. Each alarm was looked at
(`clips/fa/alarm_review.csv`, `report --reviewed`): v5g 3 spans on the real ambulance and
2 false (one event, a small blue light at night) = 0.4 false/h (95 % upper bound 1.26/h);
v5e 1 span on the ambulance (it missed the one at minute 119.5) and 3 false (a white
panel van, a city bus) = 0.6/h. Target 0.125/h; showing it needs ~24 h with no false
alarm.

Next (v5i): more Turkish hard negatives from cameras never used for testing (Şerifali–
Çamlıca and Kadıköy recordings in `clips/hn_new`, mined along tracks and checked by eye
as for v5g), aimed at white vans and trucks; compared with v5g on the development set
and Sarıyer only.

## Classifier v5i and a foundation-model probe (23.11.2026, night)

Hard negatives from new cameras: the two YouTube recordings found as "traffic cameras"
were not (Şerifali: a black screen with a company slide show; Kadıköy: a pier camera with
few vehicles), so mining them gave little. The cameras that do show traffic (İzmir,
Sarıyer) are our test and development cameras and stay out of training.

Public van crops instead: Roboflow `car-lmfdq/van-2s73c` v5 (CC BY 4.0, licence read from
the Roboflow API), 1,281 van boxes cropped as for the classifier and scored with v5g. A
public "van" set can hold ambulances, so the 32 crops with p >= 0.3 were looked at: 4 were
(or could be) ambulances and are excluded (`labeling/van_2s73c_exclude.txt`), 28 are hard
negatives (white and beige Hiace-type vans, a school bus). Most photos are used-car
listings outside Turkey, so this teaches the white-van shape, not Turkish streets.
v5i = v5g + 1,275 van crops in train/other (`atlas_training.addneg`), trained with the v5g
settings: val top-1 0.980 (v5g 0.976) on the same val crops.

Development set and Sarıyer with the chosen rule (place, mean >= 0.7), as v5g was chosen:

| | v5g | v5i |
| --- | --- | --- |
| Passages found (dev) | 14/16 | 13/16 |
| False spans in labelled dev videos | 13 | 4 |
| Ambulance-free dev videos with an alarm | 0/2 | 1/2 |
| Sarıyer alarms in 0.88 h | 0 | 2 |

The new alarms were looked at: two 23–25 px red and blue light blobs at night on
Sarıyer, and a white minibus partly hidden by a red lorry. v5i finds one passage fewer
and alarms on Sarıyer, the two criteria v5g was chosen on, so **v5g stays**; the drop in
false spans on the labelled dev videos is noted but not used to override the criteria
set in advance. One training run per classifier cannot separate the data change from
run-to-run noise (the new false alarm is again a white minibus); a fair comparison of
small data changes needs several seeds per classifier, which is the next step for
v5i-style additions.

Second seed (seed 1, same data and settings, 24.11.2026), chosen rule:

| | Passages | Ambulance-free dev videos with an alarm | False spans (dev) | Sarıyer alarms |
| --- | --- | --- | --- | --- |
| v5g seed 42 (final) | 14/16 | 0/2 | 13 | 0 |
| v5g seed 1 | 14/16 | 1/2 | 15 | 2 |
| v5i seed 42 | 13/16 | 1/2 | 4 | 2 |
| v5i seed 1 | 12/16 | 1/2 | 10 | 7 |

v5i finds fewer passages with both seeds, so the van crops cost recall; that holds. The
false-alarm counts move a lot between seeds of the same data (v5g: 0 or 2 on Sarıyer),
so the zero Sarıyer alarms of the final v5g were partly luck of the training run, and the
development false-alarm numbers carry about ±2 alarms of run-to-run noise. Val top-1:
v5g 0.976 / 0.975, v5i 0.980 / 0.977. v5g stays; future data changes are compared over at
least two seeds.

Kadıköy (5 h, pier camera) gave 14 candidate tracks, all one lit white kiosk with a red
stripe at night; marked `other` in `labeling/trackmine_v4/verdicts.csv` and kept for a
later set (none of them meets the rule, mean 0.07–0.35).

Frozen DINOv2 features (ViT-S/14, Apache 2.0) with a logistic regression on the same
v5g train/val crops (`atlas_training.embedprobe`): val accuracy 0.909 (ambulance recall
0.86), against 0.976 for the fine-tuned YOLO11s-cls. The reported strength of DINOv2
linear probes on general fine-grained sets (Oquab et al., arXiv 2304.07193) does not carry
over to ambulance vs white van with our data. The two make partly different errors (83
and 315, 36 shared), but averaging gives 0.973 and down-weighting v5g by the probe 0.977
with fewer ambulances found; not worth a second large model per crop. Not used.

## Literature pass and two cheap tests (24.11.2026)

Searched five questions tied to our weak points and read the key papers in full:

- **Track-level classification.** Hwang et al., "Cannot See the Forest for the Trees"
  (CVPR 2022, arXiv 2206.02116) classify a whole tracklet with a transformer over its
  RoI tokens (3 encoder layers, 8 heads). Gains are over QDTrack's own per-frame classes
  (TAO val TrackAP50 15.8 → 19.9; YouTube-VIS 34.4 → 37.7 AP), not over plain score
  averaging, and it is trained end to end with the tracker on video tracklets (sparse
  video labels alone: 6.5 TrackAP50). Not usable with our data now; our mean over the
  track stays.
- **Train/test resolution.** Touvron et al., FixRes (NeurIPS 2019, arXiv 1906.06423):
  random-resized-crop training makes objects look larger in training than at test
  (E[r_test/r_train] ≈ 0.80); a ResNet-50 trained at 224 scores 77.0 / 78.0 / 78.4 / 78.3
  at test 224 / 256 / 288 / 320, and 79.1 at 384 after fine-tuning the last layers at the
  test resolution. The paper is about scale statistics, not about pixels lost at the
  source, so it does not promise better small ambulances.
- **Higher input resolution for fine-grained classes.** FungiTastic (arXiv 2408.13632)
  reports about +5 points from 224 to 384 for almost all architectures; Cui et al.
  (arXiv 1806.06193) large gains from 299 to 560 on iNat. Not testable cheaply here: the
  crop sets are stored at 224 px and the mined crops cannot be cut again without
  re-running the mining, so training at 288 or 320 would only upsample the same pixels.
  If the crop pipeline is rebuilt, store crops at 320 px; most ambulances that fail are
  smaller than 224 px anyway, where this gain cannot apply.
- **Low-resolution vehicles.** Tas et al. (Sensors 2022) and arXiv 2309.16390 train on or
  distil to low-resolution vehicle images; together with Peng et al. (1605.06695) this
  supports our degraded low-resolution copies rather than super-resolution.
- **False positives on fixed cameras.** Training-free background embedding (BEM, arXiv
  2604.11714), empty-scene negatives (US8385632), per-region thresholds (US12682481),
  adversarial masks for repeat false detections (US11978247 / US12387480), per-location
  classifiers (Roth et al., CVPR 2009) and tracking-based adaptation (Spinello et al.,
  > 50 % fewer false positives on RGB-D). Our once-per-place memory is the cheapest of
  these; per-camera negatives from empty footage are the next step once a real camera
  (İZUM) is available.
- **Emergency-vehicle literature.** Little CCTV work: most papers use web images, aerial
  views (arXiv 2412.05394) or the beacon alone (ABLDataset, arXiv 2603.05058); sound
  fusion is reported to cut vision false alarms (ETASR 2026, "False Positive Reduction
  in Emergency Vehicle Detection Using a Multimodal Edge-Based System"). The MDPI 2024
  GAN paper (Vehicles 6(3), 53) could not be read (HTTP 403) and is not cited for content.

Two tests that need no training, on the development set and Sarıyer only:

| Test | Result | Decision |
| --- | --- | --- |
| v5g at test size 192 / 224 / 256 / 288 / 320 (val crops, FixRes idea) | accuracy 0.974 / 0.976 / 0.976 / 0.976 / 0.970; ambulance recall falls 0.85 → 0.76 as size grows, other recall rises 0.991 → 0.996 | No gain, it acts like a stricter threshold; stay at 224 |
| Track mean weighted by box width (weight min(1, max(0.25, w/96))) | v5g seed 42: false spans 13 → 12, passages and Sarıyer unchanged; seed 1: Sarıyer 2 → 1 | Within run-to-run noise; not used |

## A benchmark that can tell classifiers apart (24.11.2026)

Counting alarms on the development videos cannot separate two classifiers: two training
runs of the same data differ by ±2 alarms. So a fixed set of hard tracks was built from
the development videos and Sarıyer only (test sets untouched): `atlas_training.trackmine`
with v5g at candidate p >= 0.1 proposed 205 tracks; each was looked at and marked
ambulance (28), other (123: white vans and minibuses, buses, a fire engine, a police car,
billboards, a road sign, night tail lights) or skip (54: the track jumped between
vehicles, overturned ambulances, unclear night scenes). Data:
`labeling/bench_v1{,_sariyer}/verdicts.csv`. `atlas_training.bench` scores every crop
offline (40 s for five classifiers, at most 60 crops per track spread evenly), applies
the track rule (mean >= 0.7 over >= 5 crops) and bootstraps over tracks, paired between
classifiers (* = 95 % interval of the difference excludes 0):

| Classifier | False-alarm tracks (of 123) | Ambulance tracks raised (of 28) | FP crops | Recall crops |
| --- | --- | --- | --- | --- |
| v5e | 0.024 | 0.571 | 0.145 | 0.730 |
| v5g (final) | 0.008 | 0.786 | 0.051 | 0.942 |
| v5g seed 1 | 0.016 | 0.786 | 0.043 | 0.916 |
| v5i | 0.008 | 0.786 | 0.058 | 0.916 |
| v5i seed 1 | 0.041 | 0.714 | 0.055 | 0.926 |

- v5g vs v5e: +0.214 ambulance tracks [+0.07, +0.36] *, FP crops −0.095 [−0.16, −0.04] *,
  recall crops +0.21 *. The mined crops (v5g) are a real gain, now shown with an interval.
- v5g vs its second seed and vs v5i: no clear difference on any measure except v5i's
  recall crops (−0.027 [−0.055, −0.006] *), which agrees with the development videos
  (fewer passages). v5i seed 1 raises more false-alarm tracks than v5g (+0.033 *).
- So the earlier conclusions hold, now with intervals: v5g stays; v5i is not better.

Limits: the tracks were proposed by v5g, so the set holds more of v5g's mistakes than of
another classifier's (it is harder on v5g, and v5g's ambulance tracks all reached
p >= 0.1 somewhere); 28 ambulance tracks give intervals of about ±0.15 on track recall.
Crop-level rates are the more sensitive measure for small changes. To grow the set,
mine new development footage with several classifiers and keep the union.

## Classifier v5j and a second seed (25.11.2026)

New data: 25 Turkish videos (`clips/tr4`, leakage-checked against test2/test3 with
`atlas_training.leakcheck`; five dropped), mined with v5g and looked at track by track
(`labeling/trackmine_v5`: 35 ambulance, 34 other, 32 skip). v5j = v5g + 510 ambulance
crops + 64 hard-negative crops. The bench was grown with seven more development videos
(`clips/dev2`, bench only; `labeling/bench_v2`) to 48 ambulance / 188 other tracks.

| Classifier | False-alarm tracks | Ambulance tracks raised | FP crops | Recall crops |
| --- | --- | --- | --- | --- |
| v5g (final) | 0.011 | 0.750 | 0.052 | 0.919 |
| v5g seed 1 | 0.011 | 0.750 | 0.047 | 0.886 |
| v5j | 0.016 | 0.688 | 0.058 | 0.834 |
| v5j seed 1 | 0.011 | 0.729 | 0.048 | 0.884 |

- The first v5j run lost recall crops against v5g (−0.086 [−0.18, −0.02] *), mostly on
  night ambulances. The second seed does not: v5j seed 1 vs v5g seed 1 is −0.001
  [−0.04, +0.04]. Against v5g (seed 42) both v5j runs are lower, but so is v5g's own
  second seed (−0.034 [−0.065, 0.000]); the bench tracks were proposed by v5g seed 42,
  which favours that one run. So the first v5j result was mostly run-to-run noise.
- v5j is not adopted: over two seeds it is not better than v5g on any measure, and the
  new data did not buy a measurable gain. v5g stays.
- The night red-light negatives first suspected as the cause are only one or two of the
  64. Looking at all 64 found one real label error: a crop where the tracker had jumped
  from a grey van to an ambulance (track `p2Sx_COlRrI/86`), and two crops of a bus track
  with a whole ambulance in frame (`/157`). Track-level verdicts can hide such frames;
  the three crops are now in `trackmine_v5/check/exclude.txt`. v5g scores do not single
  them out (mined negatives score high by design), so the check stays by eye.
- A planned ablation (v5k: v5g + the new positives only, `datasets/crops_v5k`) is not
  trained, since there is no drop left to explain.

Lesson for the method: one seed per data change is not enough even on the bench; compare
the mean of two seeds, and prefer a bench proposed by several classifiers.

## Short, confident tracks (25.11.2026, night)

Of the 9 bench ambulance tracks v5g misses with the running-mean rule, 6 have only 3–4
crops, all at p ≈ 1.0 (brief glimpses, or pieces of a track the tracker broke after a
glare or an occlusion; seen in a night traffic demo as an ambulance turning orange each
time it got a new track number). A second path was added to the place rule
(`alarm_once_per_place(..., short_frames, short_threshold)`, off by default): a track
with fewer than 5 frames also alarms once it has `short_frames` frames at mean >=
`short_threshold`. A sliding-window mean was tried as well and was worse at every
setting (window 5 raises 13 of 188 other tracks at 0.7; windows >= 8 lose recall, as most
tracks are short).

| Rule (v5g) | Bench ambulance tracks | Bench other tracks | Dev passages | Dev false spans | Sarıyer spans |
| --- | --- | --- | --- | --- | --- |
| mean >= 0.7, >= 5 frames (chosen) | 39/48 | 4/188 | 14/16 | 13 | 0 |
| + >= 3 frames at >= 0.9 | 45/48 | 4/188 | 14/16 | 14 | 0 |
| + >= 2 frames at >= 0.8 | 45/48 | 5/188 | 14/16 | 17 | 0 |

Not adopted. The gain is per track, not per passage: on the development videos every
passage the short tracks belong to is already found by a longer track of the same
ambulance, while each setting adds 0–4 false spans. The bench counts tracks, so it
overstates rule changes that only help broken tracks; rule changes are judged on
passages. (A first run of this comparison merged two seeds' runs of the same videos,
which overwrite each other by video name, and used no shot cuts; it was discarded.)

## Ensembles and mirror TTA (25.11.2026, night)

`atlas_training.bench` now takes `a.pt+b.pt` (mean p of the members) and `a.pt@flip`
(mean of the crop and its mirror image). Bench, v5g = 0.750 ambulance tracks, 0.052 FP
crops: two-classifier ensemble 0.708 / 0.037, four-classifier ensemble 0.688 / 0.032,
v5g + flip 0.792 / 0.041, two + flip 0.729 / 0.036. Averaging lowers false-positive
crops (clear) but pulls confident scores towards the middle, so fewer ambulance tracks
reach 0.7; lowering the threshold to compensate would tune on the bench. Mirror TTA was
the only promising one (+0.042 tracks, interval [0, +0.10], not clear) and was run on the
development set with `tracks.py --tta`: 13/16 passages, 12 false spans (v5g 14/16, 13).
Not adopted; it would also double the classifier's cost.

## Turkish regulation that affects the labels

- Lights: ambulances use blue-red or blue beacons (Gecis Ustunlugune Sahip Araclar
  Hakkinda Yonetmelik); fire trucks red. ABLDataset covers blue only. Observed on Turkish
  ambulances (team, 21.11.2026): red and blue flash fast one after the other, sometimes
  together, so nearly every frame shows a lit red or blue light; "lit" counts either
  colour, and a window of about 0.5-1 s is enough.
- Scope: beacon state (FR-07) and the long footage for false alarms per hour (NFR-05) are
  not part of S4PT-52 and have no task yet; noted here for whoever takes them.
- Livery (Ambulanslar ... Ambulans Hizmetleri Yonetmeligi, Resmi Gazete 08.01.2025,
  article 8): emergency and intensive-care ambulances white with fluorescent red
  reflective strips; **patient-transport ambulances grey (RAL 7004) with blue strips**.
  The Health Minister announced the grey transport livery from the start of 2026.
- Decision (21.11.2026): grey patient-transport ambulances are out of scope. The model
  targets white emergency ambulances with red strips; grey transport ambulances are not
  labelled as ambulance and are not expected to raise an alarm. Stated as a limit in the
  results note.

## A larger classifier (S4PT-69, 04.12.2026)

After the extended held-out set (RESULTS.md 6.1), the first idea was capacity: the same
v5g crops trained with yolo11m-cls (10.4 M parameters, about twice yolo11s-cls), same
settings and seed (`runs/cls/crops_v5g_m`). Validation top-1 is the same (0.974 vs
0.976). Bench (48 ambulance / 188 other tracks, `runs/eval/bench_s69_m.json`):

| Classifier | False-alarm tracks | Ambulance tracks raised | FP crops | Recall crops |
| --- | --- | --- | --- | --- |
| v5g (final) | 0.011 | 0.750 | 0.052 | 0.919 |
| v5g seed 1 | 0.011 | 0.750 | 0.047 | 0.886 |
| v5g, yolo11m-cls | 0.021 | 0.708 | 0.067 | 0.870 |

The larger model is worse than both v5g runs on every measure (differences inside the
intervals: false-alarm tracks +0.011 [-0.016, +0.037], ambulance tracks -0.042
[-0.125, +0.042]). Not adopted, and no second seed was trained: one seed cannot show a
gain, but there is no gain in either direction to confirm, and the model would cost
more per crop. The errors are limited by the data (look-alike vehicles and signs the
classifier has not seen as negatives), not by capacity, so the next step is hard
negatives from new street footage.

## Night and hard-negative data: classifier v5k (05.12.2026)

Aim: lift the weak cases found in test4–test6 (night ambulances, overturned ambulances,
night convoys from elevated cameras; v5g scored many such crops 0.0–0.2) and cut false
alarms on police vans, fire engines, lit shop fronts and brake lights. New footage, all
leakage-checked against every test and development video (`atlas_training.leakcheck
--within`; the only matches were rejected test7 candidates that are in no label file):
22 night videos (`labeling/trackmine_night`, `trackmine_night2`: 417 tracks looked at)
and 3 street videos for hard negatives (`labeling/trackmine_v6`: 150 tracks, all other).
`atlas_training.buildmined` preview sheets were checked crop by crop; 181 crops were left
out (`v5k_preview/exclude.txt`: the track sat on the car next to the ambulance, a tree
trunk or a caption filled the crop, a police van that may be an ambulance, a negative
crop with an ambulance in it). v5k = v5g + 1,182 ambulance crops (plus their low-resolution
copies) + 840 negative crops; trained with the v5g settings, two seeds. (The name v5k was
reserved earlier for an ablation that was never trained; it is reused here.)

Bench (48 ambulance / 188 other tracks, `runs/eval/bench_v5k.json`; tracks proposed by
v5g seed 42, which favours that run):

| Classifier | False-alarm tracks | Ambulance tracks raised | FP crops | Recall crops |
| --- | --- | --- | --- | --- |
| v5g (final) | 0.011 | 0.750 | 0.052 | 0.919 |
| v5g seed 1 | 0.011 | 0.750 | 0.047 | 0.886 |
| v5k | 0.011 | 0.667 | 0.037 | 0.877 |
| v5k seed 1 | 0.016 | 0.646 | 0.035 | 0.861 |

- v5k raises fewer false crops (0.036 vs 0.050 averaged over seeds), but fewer ambulance
  tracks: −0.083 [−0.19, 0.00] and −0.104 [−0.19, −0.02] * against v5g. The new negatives
  make it stricter, not sharper.
- A lower track threshold does not recover it: at 0.6, v5g 0.812 vs v5k 0.708 / 0.771;
  at 0.5, 0.833 vs 0.792 / 0.792, with the same false-alarm share for all
  (`bench_v5k_t0.6.json`, `_t0.5.json`).
- Development frames with a labelled ambulance (`atlas_training.diagnose`, detector crops
  at p >= 0.5): night 20 / 24 of 27 for v5g's two seeds, 23 / 20 for v5k's; day 84 / 80 of
  119 for v5g, 77 / 71 for v5k. No night gain; a day loss.

**v5k is not adopted; v5g stays.** Third data addition in a row (v5i, v5j, v5k) without a
measurable gain. As found for v5h, the night crops v5g misses are often 40–64 px wide and blurred by
headlights and beacons; at that size the crop holds little a classifier can learn from,
and adding them mainly shifts the decision boundary. The remaining errors are better
addressed by a larger detector input for distant vehicles or more pixels per vehicle
(camera placement) than by more classifier data.

## Can the track rule buy precision? (05.12.2026, after test7)

Over test2–test7 precision is 86 % (target 90 %). The used test sets may not be used to
choose a rule, so the question was put to data v5g never saw in training: the 25 night
and street videos mined for v5k (`labeling/trackmine_night`, `_night2`, `_v6`: 104
ambulance and 350 other tracks, checked by eye; these videos are not in any test set and
v5g was not trained on them). `atlas_training.bench`, two v5g seeds:

| Rule | False-alarm tracks (of 350) | Ambulance tracks raised (of 104) |
| --- | --- | --- |
| mean >= 0.7, >= 5 frames (chosen) | 0.009 / 0.011 | 0.625 / 0.663 |
| mean >= 0.7, >= 8 frames | 0.006 / 0.009 | 0.587 / 0.615 |
| mean >= 0.8, >= 5 frames | 0.003 / 0.003 | 0.596 / 0.587 |
| mean >= 0.8, >= 8 frames | 0.003 / 0.003 | 0.558 / 0.558 |

On these videos the chosen rule raises 3–4 of 350 look-alike tracks against 65–69
ambulance tracks, so its track-level precision here is about 95 %. A stricter rule
removes 1–3 false tracks and costs 3–8 ambulance tracks: no clear gain, and on the
development videos (`g5g_dev.json`) mean >= 0.8 also loses a passage (13/16 instead of
14/16). The development videos cannot measure precision (most of their "false" spans are
real ambulances), and the bench `other` tracks are too few for the 1–2 % effects at stake.
Not changed: the rule stays as fixed on 23.11.2026.

What this says about the 86 %: the false alarms of test4–test7 come from situations
this data hardly has (signs and shop fronts the detector boxes as vehicles, gendarmerie
and police vans with beacons, white vans filmed from a motorbike in dense traffic, glare
at night). Raising precision to 90 % with evidence needs (1) a precision development set
of such scenes, labelled by alarm review, to choose a fix on, and (2) a fresh held-out
set to confirm it; every test set collected so far is now used.

## A precision development set; work stopped (06.12.2026)

Following the plan above: new local-news, motorbike and dashcam videos were screened
(studio, animated, parking-lot and camera-wall videos went to training only), then split
by seed 20261206, stratified by day, night and news, into dev3 (14), a training part
(14) and test8. The leakage check dropped one test8 video (same phone footage aired by
another channel as a training video); one more was excluded (filmed from the seat of a
motorcycle ambulance). test8: 15 videos, 7 with an ambulance, labelled every 2 s before
any model run.

v5g on dev3: 151 spans checked by eye, about 25 false (about 83 % real; about 55 %
without the one video that follows an ambulance). The false ones are new kinds: rears of
white minibuses at night, trucks with red and white print, far white cars and tail
lights, a yellow bin with red print. Mining the training part for hard negatives was
started and stopped when the task was closed; no classifier was trained on it.

Classifier v5l (later the same day): the training part was mined with v5g (221 tracks,
each looked at: 174 other, 12 ambulance, 35 skipped as mixed or unclear; 2 crops left out
after the preview), giving 1,285 negative and 155 ambulance crops on top of v5g; trained
with the v5g settings, one seed. Results:

- bench (48 ambulance / 188 other tracks): false-alarm tracks 0.021 vs 0.011, ambulance
  tracks 0.729 vs 0.750; night tracks (104 / 350): 0.006 vs 0.009 and 0.577 vs 0.625;
  false crops halved at night (0.024 vs 0.045). Again stricter, not sharper (as v5k).
- dev3: false spans about 23 -> 10 (the red and white truck, far cars, the bin and the
  night tail lights went; the night minibus stayed), no ambulance event lost.
- test8, scored once after the choice: 39/64 real alarms vs 45/70 for v5g; 7/8
  ambulance videos for both (RESULTS.md 6.3). Not adopted.

Fourth data addition in a row (v5i, v5j, v5k, v5l) without a held-out gain. A 14-video
development set is too small to choose on: its false alarms are a few scenes, and fixing
them does not generalise. Next step, if any: a larger detector input or a second-stage
check on the alarm itself (beacon light, red cross / crescent, "AMBULANS" lettering)
rather than more classifier crops.

Speed (06.12.2026): `atlas_training.tracks --hw-decode` decodes the video on the GPU
(FFmpeg D3D11VA through OpenCV 4.x, no rebuild): 3,532 vs 902 frames/s on a 720p clip;
frames differ by about 1.4 grey levels on average, so runs with it are not bit-equal to
earlier ones. `--half` runs the detector and classifier in FP16. Both are off by default.

## Real Turkish city cameras: yellow taxis, and foreign ambulances in the data (06.12.2026)

v5g was run on the daytime İBB recordings (two cameras, 2.26 h). Almost every alarm was
a yellow taxi: about 86 false spans (about 38 per hour) and about 3 real ones. A team
member's run on 5.67 h of other Turkish street recordings agreed (precision 2–9 %,
8.5–9.2 false alarms per hour; the examples shared were city buses). The YouTube held-out
sets (Section 6 of RESULTS.md) did not show this, because they hold few yellow taxis.

Cause: the ambulance class was 36 % Roboflow crops (1,884 of 5,235), and all three
Roboflow sets are foreign: special_vehicles_small_ds is Polish (many yellow ambulances),
emergency_vehicles_detection is mostly British (yellow-green chequered), and
emergency_vehicles_night is mostly American and Indian. The classifier learned
"yellow van = ambulance". Turkish emergency ambulances are white with red strips
(section "Turkish regulation that affects the labels"), so this data teaches the wrong
cue for this project.

Decision: the ambulance class is Turkish only. Foreign ambulance crops are removed from
training and validation; foreign "other" crops (cars, vans on foreign roads) are kept as
negatives. Every new model is checked on real Turkish city cameras before the YouTube sets.

- v5n: v5g minus the 85 yellow-livery ambulance crops, plus 590 yellow-taxi negatives
  mined from camera ibb-s269. Partial fix (only the yellow ones removed).
- v5o: all 1,884 foreign ambulance crops removed from training (and 263 from validation),
  plus the same taxi negatives: 3,351 Turkish ambulance and 15,432 other crops.

Both were tested on camera ibb-s258 (daytime, never used for training) and on the
benches: on ibb-s258 both went from 17 false alarm spans (v5g) to 0, keeping the 3 real
ones. Bench ambulance tracks dropped by day for both (0.750 -> 0.625) and for v5o at night
(0.625 -> 0.490). v5o was chosen (Turkish only); the night gap needs Turkish night
ambulance data, not foreign data.

## Turkish night data and a livery gate (07.12.2026)

The 22 Turkish night videos mined for v5k (`trackmine_night`, `_night2`, checked by eye)
were split by video: 8 for training (55 ambulance tracks, plus 2 videos with negatives
only; `labeling/nightsplit_tr`) and 6 for measuring (49 ambulance tracks;
`labeling/nightsplit_ev`, with the street negatives of `trackmine_v6`). The crops of the
training half had all been checked crop by crop for v5k; its 6 exclusions were carried
over. Night numbers below are on the measuring half only.

| Classifier | İBB s258 false / real spans | bench day: false / ambulance tracks | night half: false / ambulance tracks |
| --- | --- | --- | --- |
| v5g (foreign data) | 17 / 3 | 0.011 / 0.750 | 0.014 / 0.592 |
| v5o (Turkish only) | 0 / 3 | 0.021 / 0.625 | 0.010 / 0.490 |
| **v5p** = v5o + Turkish night half | 1 / 3 | 0.021 / 0.729 | 0.019 / 0.531 |
| v5q = v5p + tr4/tr5 tracks, up to 30 negatives per track | 1 / 3 | 0.000 / 0.396 | 0.010 / 0.510 |
| v5r = as v5q, up to 5 negatives per track | 0 / 3 | 0.005 / 0.542 | 0.005 / 0.531 |

- v5p brings day recall back to v5g's level without foreign data and gains at night over
  v5o. Its one İBB false alarm is a small, far white vehicle.
- The tr4/tr5 tracks (311 never-checked crops looked at by eye: a dark grey van that may
  be a patient-transport ambulance and caption-filled frames left out) made the
  classifier stricter again: many near-copies of one city bus at night, one lit kiosk and
  one sign. As with v5j and v5l, these additions do not help; v5q and v5r are not adopted.

Livery gate (`atlas_training.livery`, `tracks --livery-gate`, bench spec `@gate`): Turkish
emergency ambulances are white with red strips, so a crop whose centre is strongly
yellow is not one. Colour shares of the centre 60 % of every crop with p >= 0.5, on the
development tracks (351 ambulance, 442 other; bench, mined and İBB s269 taxi tracks):
yellow is almost absent on ambulances (90th percentile 0.6 %) and common on the false
ones (90th percentile 44 %). A 10 % yellow gate removed every taxi track (104/104) and
119 of 442 other tracks, but 3 ambulance tracks, all night scenes where sodium street
lights make the white body yellow. Gating only daylight crops (under 10 % dark pixels)
kept all 351 ambulance tracks and still removed every taxi track. On the benches it
changes nothing (no yellow vehicles there); the İBB cameras are where it counts.

Red-strip veto (08.12.2026, rejected): the idea was to drop an alarm whose crops show no
red, since the remaining false alarms are mostly white vans. Measured on the development
benches with v5u (3 seeds + gate), red share = strongly red pixels (hue <= 8 or >= 170,
saturation >= 90, value >= 70) in the centre 70 % of each crop, 90th percentile per
track: raised ambulance tracks have a median of 4.6 % (day) and 4.4 % (night), but the
"other" tracks the ensemble scores high have more red, not less (median 8.0 % day,
6.7 % night: red cars, lorries, advertising). A veto at 1 % would cost 1 of 31 day and
2 of 25 night ambulance tracks and remove none of the hard other tracks. Far and night
ambulances show too few red pixels for the strip to be a reliable cue at CCTV
resolution; the strip helps only as part of what the classifier already learns.

## After the held-out score: second opinions, evidence rule, regularisation (08.12.2026)

Held-out test2–test8 (RESULTS 6.6): v5u + gate recall 88.5 %, precision 93.0 %. The
missed ambulance videos were sorted by cause: 9 of 16 had a
long, large, clear ambulance track whose mean p stayed at 0.33–0.61 (clear front views,
overturned ambulances after crashes, night with beacons, a private ambulance with blue
strips), 5 had tracks shorter than 5 crops, 2 had no track at all. The livery gate
zeroed none of their crops. So the main loss is a classifier that is unsure on clear
Turkish ambulances, not the gate or the detector. Everything below was measured on the
development track benches only (day: bench_v1, bench_v1_sariyer, bench_v2, 48 ambulance /
188 other tracks; night: nightsplit_ev, trackmine_v6, 49 / 209), never on held-out data.

- **DINOv2 linear probe as a second opinion** (`atlas_training/probe.py`, frozen
  ViT-S/14 + logistic regression on the v5u crops). Alone it raises night recall
  (0.65 vs 0.51) at six times the false-alarm tracks (0.033 vs 0.005). As a veto
  (per-crop minimum with v5u) it costs 12 points of day recall and 40 on the İBB s269
  tracks; as a raiser (maximum) it lifts recall 17–25 points but false-alarm tracks to
  0.037 day and 0.086 night. Not adopted.
- **Sequential evidence rule (SPRT, `atlas_training/evidence.py`)**, calibrated per
  day/night on one half of the videos and tested on the other (crop sizes are not
  kept in the bench, so one size cell). For v5u it raised more day false alarms than
  the mean rule at similar recall (alpha 0.01: 0.037 / 0.71 vs mean >= 0.6:
  0.005 / 0.73); for v5g it matched the mean rule. The per-crop likelihood tables are
  too coarse with ~50 ambulance tracks per light; not adopted. It may be worth a new
  try once the hospital-camera data gives several hundred ambulance tracks.
- **Combinations of v5g and v5u** (mean of the four nets, per-crop maximum, minimum):
  every one sits on about the same recall/false-alarm curve as v5u with a lower
  threshold; OR at 0.7 gives 0.016 / 0.81 day, 0.014 / 0.63 night against v5g's
  0.011 / 0.75 and 0.014 / 0.59, within the bootstrap noise.
- **v5w** (v5u data, 15 epochs, dropout 0.2, cosine learning rate, against the rising
  validation loss): one seed, day 0.016 / 0.60 vs v5u 0.000 / 0.69, night
  0.005 / 0.55 vs 0.010 / 0.53. Validation loss still rose. Not adopted.

- **Threshold of v5u, development videos** (`runs/eval/tracks/run_v5uEg_dev.sh`:
  dev 9 labelled videos, dev3 14 videos, Sarıyer 0.88 h ambulance-free). Threshold
  0.7 / 0.6 / 0.5: dev ambulance videos 5/7, 6/7, 6/7 (1 false span each); dev3 alarm
  spans 112, 114, 116 (not labelled; v5g: 151 at 0.7); Sarıyer 0 at all three (v5g: 0
  at 0.7, 8 at 0.5). With the bench (0.6: day 0.005 / 0.73 vs 0.000 / 0.65 at 0.7, night
  equal), **0.6 is the candidate operating point for v5u**, chosen on development data
  only. It is not scored on test2–test8 (already used); it waits for the new held-out
  set from the hospital cameras (test9).

Conclusion: with the present data the models trade recall for precision along one
curve; neither a second network, a different decision rule nor regularisation moves
the curve. What moves it is more varied Turkish ambulance data (night, hospital
entrances, crashes), which the hospital-camera recordings are for. The operating point
(threshold) is chosen on the development videos and confirmed once on a new held-out
set.

## v5x and the test9 score (09.12.2026)

- **v5x** = v5u + the crops mined at ibb-s713 at night (16 ambulance, 252 negative after
  the eye check; most s713 tracks were far headlight glare). Three seeds. Development
  benches (`runs/eval/bench_v5x.json`, `bench_v5x_night.json`): day ambulance tracks v5xE 0.604 vs
  v5uE 0.646 (difference -0.042 [-0.125, +0.042]), night 0.510 vs 0.510, night false-alarm
  tracks 0.010 vs 0.005. No gain; not adopted, not scored on test9.
- **test9** (RESULTS 6.7): v5u + gate found 0/5 night passages at 0.6 and 0.7 and raised no
  alarm in 2.61 h. The ambulance crops are blurred, sodium-lit boxes with a beacon; the
  classifier gives them p 0.000–0.12. A livery classifier cannot work on this view at
  night. Any night method for such cameras needs the beacon (FR-07) plus a way to tell an
  ambulance from a police car, and must be developed on development footage (ibb-s713,
  the night half of the mined videos), then checked on a new held-out recording.

## DINOv2 fine-tuned classifier and a beacon rule (09.12.2026)

`atlas_training/finetune.py`: DINOv2 ViT-S/14 (timm `vit_small_patch14_dinov2.lvd142m`),
the whole network fine-tuned on the v5x crops (same 224 px crops and classes as
YOLO11s-cls), AdamW, learning rate 2e-5 for the backbone and 4e-4 for the head, 8 epochs,
cosine schedule, label smoothing 0.1, mild augmentation (crop scale 0.7-1, flip, colour
jitter without hue, so the red strips keep their colour). The last epoch is kept; no
choice on validation numbers. About 85 s per epoch on the laptop GPU.

Development benches, three seeds averaged, with the livery gate (false-alarm tracks /
ambulance tracks raised; paired bootstrap against v5uE + gate, * = interval excludes 0):

| | day 0.7 | night 0.7 | day 0.6 | night 0.6 |
| --- | --- | --- | --- | --- |
| v5uE + gate | 0.000 / 0.646 | 0.005 / 0.510 | 0.005 / 0.729 | 0.005 / 0.531 |
| DINOv2 (3) + gate | 0.005 / 0.729 * | 0.014 / 0.612 * | 0.011 / 0.792 | 0.019 / 0.612 |

Recall differences at 0.7: day +0.083 [+0.021, +0.167], night +0.102 [+0.020, +0.184].
The first change in this project that moves night recall beyond the noise, at the cost
of about 2 more of 209 hard "other" night tracks.

Development videos (dev, 9 videos, 16 passages, mean rule n = 5):
- DINOv2 at 0.7: 13/16 passages, 12 false spans; v5uE at 0.7: 9/16, 5 false spans.
- v5uE needs threshold 0.5 for 13/16 and then has 17 false spans. At equal recall DINOv2
  has fewer false alarms; at equal threshold it has more.

Not finished: dev3, Sarıyer (false alarms with no ambulance) and the İBB s258 day clips.
The run on dev3 stopped with a CUDA "illegal memory access" and the laptop's display
driver reset (nvlddmkm event 153), the second driver crash in two days, this time with
one GPU job only (GPU at 88 °C). These runs need a cooler or another machine.

Compute (`torch.utils.flop_counter`, one 224 px crop): DINOv2 ViT-S/14 12.3 GFLOPs,
YOLO11s-cls 1.5 GFLOPs, about 8 times more per crop and per seed. A three-seed ensemble
needs its speed measured against NFR-02. Not adopted yet; if adopted it must be scored once
on a new held-out set, since test2-test9 have been used.

Beacon rule (`atlas_training/beaconrule.py`; renamed from `beacon.py` so as not to clash with the beacon classifier tool of S4PT-68): on test9 the night passages showed only a
flashing blue/red light, the body and strips were not visible (RESULTS 6.7). A track
counts as an ambulance track also when its lit red or blue share changed (flashed) in at
least k frames over at least s seconds, the box moved at least m box widths (a parked van
under a blue shop light, the main ibb-s258 false alarm, does not count) and the box is
wide enough; the place rule then alarms on it once. `tracks.py --candidate-lit` reads
frames faster while a box is lit, so a beacon is sampled at 12.5 fps. A first look on the
day development videos (not its purpose): 6/7 passages instead of 5/7, false spans 1 to 4.
It is a tool only: a beacon is not proof of an ambulance (Turkish police and fire vehicles
also flash blue and red), the night development runs (nightsplit, ibb-s713) did not run
because of the driver crash, and no rule is chosen.

Beacon colours in Turkish law (09.12.2026, read in Resmi Gazete 02.02.2021 no. 31383,
resmigazete.gov.tr/eskiler/2021/02/20210202-2.htm; later amendments of art. 7 not checked): Geçiş Üstünlüğüne Sahip Araçlar
Hakkında Yönetmelik art. 7(1)(a) gives ambulances, organ/blood transport and traffic and
general police the same colours, blue-red or blue; art. 7(1)(b) gives fire, wildfire and
disaster vehicles red; art. 3(1)(d) asks for a rotating or flashing light visible from
150 m and sets no flash rate. So beacon colour can set fire vehicles (red only) apart, but
by law it cannot tell an ambulance from a police car, and no flash pattern is prescribed
to use instead. A beacon rule therefore needs a second cue for "ambulance": the white box
body of an emergency ambulance (Ambulans Hizmetleri Yönetmeliği 2025, art. 8: emergency
ambulances white; patient-transport ambulances grey with blue strips), vehicle size and
shape, or the classifier's p even when low.

Night beacon runs (09.12.2026, v5u + gate, `--candidate-lit 0.01`, without `--hw-decode`,
one GPU job, peak 71 °C; `runs/eval/tracks/beacon_night.json`). Rule chosen on nightsplit_tr
only (0.71 h, 20 passages): every grid setting gives the livery rule's own 18/20 and 8
false spans, so the beacon adds nothing there (these night videos are close enough to see
the body). Chosen setting (flicker 0.005, k 3, span 2 s, move 0.5, min_w 20, min_p 0.02)
scored once on the measuring runs:

| Measuring runs | Hours | Livery rule only | With beacon |
| --- | --- | --- | --- |
| nightsplit_ev (9 videos) | 0.50 | 17/23 passages, 13 false spans | 16/23, 15 |
| ibb-s713 night (53 clips) | 2.60 | 1/1, 4 | 1/1, 9 |
| Together | 3.10 | 18/24, 17 | 17/24, 24 |

**Beacon rule not adopted:** it loses a passage and adds false alarms (s713: 4 → 9 in 2.6 h,
flashing vehicles that are not ambulances), in line with the law above (police use the same
colours). The development data has only one far night passage (s713), so the test9 case
(far camera at night, only the beacon visible) cannot be designed on yet; it needs night
footage of Turkish ambulances seen from far, kept apart from test9.

Static-place memory for NFR-05 (09.12.2026, CPU only, saved runs): most ibb-s258 false
alarms are one parked van under blue shop light, alarmed again in every clip (RESULTS 7).
`alarm_once_per_place` now takes `static_seconds` / `static_move` / `static_window`: a place
whose alarming track stood within `static_move` box widths for `static_seconds` is held
back for `static_window` (6 h) instead of 30 min; a moving track that crosses it is still
released when it leaves. `places` and `t_offset` carry the memory from clip to clip, as on
a camera that records without breaks. Tests in `tests/test_tracks.py`.
On the development runs (v5u + gate, dev, dev3, Sarıyer, ibb-s258 day clips with memory
carried) every setting tried (60/120/300 s, 0.25/0.5 widths) gives exactly the place rule's
numbers at 0.7, 0.6 and 0.5 (dev 9/16 passages at 0.7; dev3 112 spans; Sarıyer 0; s258 day 3).
So it costs no development passage, but its gain cannot be measured: v5u gives no repeated
parked-vehicle alarms on any development run (Sarıyer is already 0 at 0.5). The only
footage with the van is the held-out ibb-s258 rest, which is not used for choosing. Not
adopted; it must be scored once on a new held-out recording with a parked vehicle under
light.

## Sources

Akdag et al., Critical Vehicle Detection for ITS, VEHITS 2022 ·
Fan et al., Detection of Active Emergency Vehicles, arXiv 2212.13696 ·
Zhang et al., ByteTrack, ECCV 2022 · Jin et al., Unsupervised Hard Example Mining from
Videos, ECCV 2018 · Kisantal et al., arXiv 1902.07296 · Dwibedi et al., ICCV 2017 ·
Akyon et al., SAHI, arXiv 2202.06934 · Keles et al., arXiv 2203.04799 ·
Sochor et al., BoxCars, CVPR 2016 · Tas et al., Sensors 22(13) 4740, 2022 ·
Peng et al., arXiv 1605.06695 · ABLDataset, arXiv 2603.05058 · Fan et al.,
arXiv 2212.13696 · SAE J845 (flash rate 1.0-4.0 Hz) · Self-Supervised Scene Adaptation, CVPR 2023 ·
IEC 62676-4 pixel density (Axis white paper) · Resmi Gazete 08.01.2025 no. 32776 ·
BEM, arXiv 2604.11714 · US12430919 · US12387480 · Senior, Tian, Lu, AVSS 2010 ·
SciTePress 2019 paper 73768 · US11341753 · arXiv 2607.03131 · US8971581 ·
Geçiş Üstünlüğüne Sahip Araçlar Hakkında Yönetmelik (2918 KTK art. 71).

## Beacon state (FR-07, S4PT-68, 01.12.2026)

Correction: FlashLightNet (Sensors 25(20) 6423, 2025), cited here earlier as a beacon
method, classifies traffic signal heads (steady and flashing red / yellow) from 27 frames
of 50 fps video; it is not about emergency vehicles and is no longer cited for FR-07.

Sources read for the method:
- Fan et al. (arXiv 2212.13696, Aurora): a per-frame CNN (ResNet-18, 224 px vehicle crop)
  says "bulb on" or not; a track is active when, among its last 25 outputs (at least 6),
  more than T are positive. T = 30-50 % raised precision by about 10 % at almost the same
  recall; T = 70 % lost 20 % recall. Hard negatives: brake lights of queued vehicles,
  flashing lights of construction vehicles, sun reflections. Even an active beacon shows
  all bulbs off in 8.2 % of single frames. Only relative numbers are reported.
- ABLDataset (arXiv 2603.05058): per-frame detection of lit blue lights, no temporal rule;
  a small light is found in 63 % of daytime frames at 40 m and 23 % at 50 m (night 99 %,
  93 %). No licence, dashcam-like views: not used.
- No public dataset with beacon on/off labels from fixed traffic cameras was found, so
  the labels are made here (S4PT-69).

Why a vote of per-frame decisions and not a flash frequency: beacons flash at 1-4 Hz
(SAE J845); measuring a frequency needs at least twice that frame rate, but the pilot
cameras deliver 1-6 fps (İZUM) and 10-12 fps (İBB) (S4PT-50). A per-frame "lit beacon"
decision with a vote over the track works at any rate; a low rate only makes the vote
take longer. The colour rule of `lights.py` (change of lit red / blue share) is kept as
the baseline.

### Baseline: colour rule on the roof (development set, 01.12.2026)

`atlas_training.beacon` mined the candidate tracks of the 9 development videos and the
dev2 videos (12.5 frames/s, classifier v5g >= 0.3, plus the 5 most lit tracks per video
as hard negatives) and every track with mean p >= 0.3 or a lit roof was labelled by eye
from roof contact sheets (`eval_labels/beacon/dev/labels.csv`, 167 tracks): 34 with the
beacon on (33 ambulances, 1 fire engine), 74 without (72 other vehicles or objects, 2
ambulances), 59 unclear or skipped (32 of them ambulances whose beacon cannot be seen,
mostly by day; 25 tracks that jump between vehicles).

Best F1 of the lit red/blue share of the roof, as a vote or as a flicker (track level):

| Rule | 12.5 fps | 5 fps | 2 fps |
| --- | --- | --- | --- |
| Vote of lit frames | P 0.35, R 0.97 | P 0.34, R 0.97 | P 0.37, R 0.68 |
| Flicker (S4PT-52) | P 0.33, R 1.00 | P 0.32, R 1.00 | P 0.35, R 0.82 |

No threshold separates the classes: red cars, red signs and logos, blue bus stripes,
blue lorry boxes, blue sky and brake lights give the same lit share as a beacon. A colour
rule is not enough for FR-07; the learned per-frame classifier (Fan et al.) is the next
step. Two findings for the data (S4PT-69):
- By day the beacon is often not visible at all in compressed video (32 ambulance tracks
  unclear), so FR-07 recall by day is limited by the footage, not only by the method.
- Ambulances with the beacon off are rare in the collected videos (2), so precision on
  emergency vehicles cannot be measured yet; parked or returning ambulances are needed.

### Per-frame beacon classifier beacon_v1 (01.12.2026)

Training data: candidate and lit tracks mined from the training videos only (`clips/tr3`,
`clips/tr4`; `eval_labels/beacon/train/labels.csv` (468 tracks then, 580 after the data engine below) labelled by eye: 75 beacon on
(68 ambulances, 7 police cars), 145 off (46 ambulances parked or overturned, 99 other
vehicles and objects: red cars and signs, blue vans and signs, brake lights, news
graphics), 248 unclear or skipped). Roof strip of every frame, 224 px, weak label of the
track (Fan et al.), at most 40 frames per track, validation split by video: 6,560 images.
YOLO11s-cls, 30 epochs, no hue augmentation (colour is the signal): validation frame
accuracy 0.79-0.86 (weak labels; some frames of a beacon-on track show all bulbs off).

Track decision on the development labels (108 tracks, none used in training), best F1:

| Rule | 12.5 fps | 5 fps | 2 fps |
| --- | --- | --- | --- |
| Colour rule (baseline) | P 0.35, R 0.97 | P 0.34, R 0.97 | P 0.37, R 0.68 |
| beacon_v1, vote p >= 0.9 over >= 3 frames | P 0.90, R 0.82 (share > 0.5) | P 0.93, R 0.79 (share > 0.4) | P 0.85, R 0.68 |

Threshold and share were chosen on these same tracks, so the numbers are optimistic; the
held-out check needs beacon labels on test2/test3 (S4PT-69). Errors at 5 fps: 7 missed
(small or far ambulances at night, 44-144 px wide; elevated Ankara camera with a faint
beacon; a fire engine from the side), 2 false (a white tour minibus, a parked ambulance
close to the camera). At 2 fps (slow İZUM cameras) recall falls to 0.68: fewer frames to
vote on, as expected.

### beacon_v1 on the held-out videos (test2 + test3, 01.12.2026)

Tracks of the 49 held-out videos were mined like the development set and labelled blind
(the sheets show no beacon score; `eval_labels/beacon/test/labels.csv`, 509 tracks: 41
beacon on (35 ambulances, 5 police cars, 1 fire engine), 166 off (5 ambulances, 161 other
vehicles and objects)). The rule chosen on the development set (p >= 0.9, >= 3 frames,
share > 0.5 at 12.5 fps, > 0.4 at 5 and 2 fps) was applied once, unchanged
(`runs/eval/beacon_test_v1.json`):

| Rate | Precision (95 % interval) | Recall (95 % interval) |
| --- | --- | --- |
| 12.5 fps | 0.62 (0.47-0.75) | 0.63 (0.48-0.76) |
| 5 fps | 0.63 (0.48-0.76) | 0.63 (0.48-0.76) |
| 2 fps | 0.62 (0.45-0.76) | 0.51 (0.36-0.66) |

Only on the tracks the ambulance classifier accepts (mean p >= 0.7, as in the service):
32 tracks, 24 on: precision 0.82 (14/17), recall 0.58 (14/24) at 5 fps.

The development result (P 0.93, R 0.79) does not carry over: FR-07 is far from the
NFR-04 target (>= 90 % / 90 %). The threshold was chosen on only 108 development tracks,
and the errors show what the training data lacks:
- False beacons (15): white vans and white cars by day, a kiosk, a refuse lorry, a
  billboard truck, a gendarmerie van, two parked ambulances. The training negatives had
  few white vans; the positives are mostly white vehicles, so "white van roof" partly
  became the signal.
- Missed beacons (15): mostly night ambulances whose flash fills the whole frame or
  lights the scene (bcwIRpTqzVQ, bUAINxbrXiI), small far ones (48-88 px) and two police
  cars; at night the beacon is often not on the roof strip but everywhere.

Also found: `CqI_wy2Eim0` and `6kNqpx6T61o` in test3 show the same footage (different
files); the copy was skipped here, and the S4PT-52 clip-level numbers count it twice.

Next: add white vans, white cars and night beacon scenes from the training videos
(unlabelled pages of `labeling/beacon_train`) as hard negatives and positives, and look at
a whole-crop input instead of the roof strip for night. test2/test3 have now been used for
FR-07 once; a further version must be checked on new held-out videos (S4PT-69), not tuned
on these.

### beacon_v2: data engine and whole-crop input (01.12.2026)

Data engine (Fan et al.): beacon_v1 scored every mined track of the training videos; the
112 unlabelled tracks it called "on" (5 fps rule) were labelled by eye: mostly white vans,
white cars, buses and lorries (false beacons), 14 far police cars and one fire engine at
night (missed positives). Labels: 580 tracks (93 on, 191 off; one "on" track is marked skip, so 92 on are used). Two YOLO11s-cls models on
the same tracks: `beacon_v2_roof` (roof strip, as v1) and `beacon_v2_crop` (the whole
padded vehicle crop, so that a night beacon lighting the scene is seen).

Selection without the test sets: development tracks (108) plus the labelled tracks of
the training videos held out for validation (47; split by video, not trained on), best
rule per model on the pooled 155 tracks (`runs/eval/beacon_select_v2.txt`):

| Model | 12.5 fps | 5 fps | 2 fps |
| --- | --- | --- | --- |
| beacon_v1 (roof) | F1 0.84 | P 0.85, R 0.81, F1 0.83 | F1 0.68 |
| beacon_v2_roof | F1 0.82 | P 0.78, R 0.90, F1 0.83 | F1 0.71 |
| **beacon_v2_crop** | F1 0.85 | **P 0.86, R 0.84, F1 0.85** | F1 0.77 |

Chosen: beacon_v2_crop with p >= 0.7, at least 3 frames, more than 20 % of the last 25
frames (5 fps). The margin is small: the three models are within a few tracks of each
other on 155 tracks, and the two selection sets disagree (v1 best on the development
set, v2_crop best on the validation videos), so this choice is weakly supported. Known
weakness of the whole crop: in a queue at night, the cars next to a flashing ambulance
are lit by it (5 of v2_crop's 7 development false beacons, one Sakarya video); in the
service the beacon stage runs only on tracks the ambulance classifier accepted, which
removes most of these. The held-out sets test2/test3 were used once (beacon_v1) and are
not used to choose between versions; v2 is measured on the new held-out videos of
S4PT-69.

### beacon_v2_crop on the new held-out videos (test4 + test5, 04.12.2026)

Tracks of the held-out videos of S4PT-69 (test4 + test5, without the 31 videos excluded
from them; `eval_labels/test4|test5/labels.json`, `_excluded`) were mined, labelled blind
and committed before scoring (`eval_labels/beacon/test4`, `test5`). The rule chosen above
(p >= 0.7, at least 3 frames, more than 20 % of the last 25 frames) was applied once,
unchanged (`python -m atlas_training.beacon test beacon_test4 beacon_test5`,
`runs/eval/beacon_test45_v2.json`). 369 tracks with a clear state, 117 beacon on (106
ambulances, 4 police cars, 3 fire engines, 4 other emergency vehicles) and 252 off
(look-alike vehicles; no emergency vehicle with the beacon clearly off).

| Group | Rate | Tracks (on) | Precision (95 %) | Recall (95 %) |
| --- | --- | --- | --- | --- |
| Accepted by the ambulance classifier (mean p >= 0.7, as in the service) | 12.5 fps | 112 (96) | 0.91 (0.83-0.96) | 0.75 (0.65-0.83) |
| | **5 fps** | | **0.91 (0.82-0.95)** | **0.72 (0.62-0.80)** |
| | 2 fps | | 0.95 (0.87-0.98) | 0.64 (0.54-0.72) |
| All tracks | 12.5 fps | 369 (117) | 0.73 (0.64-0.80) | 0.70 (0.61-0.78) |
| | 5 fps | | 0.72 (0.63-0.80) | 0.68 (0.59-0.75) |
| | 2 fps | | 0.73 (0.63-0.81) | 0.58 (0.49-0.67) |

**FR-07 does not meet NFR-04** (>= 90 % / 90 %). In the service setting, precision is at
the target as a point estimate but its lower bound is 0.82, and it rests on only 16
accepted tracks that are off; recall is 0.72. beacon_v2 is clearly better than beacon_v1
on test2 + test3 (accepted tracks: P 0.82, R 0.58; all tracks: P 0.63, R 0.63), but the
two test sets differ, so the gain is not measured on the same videos.

Errors on the accepted tracks at 5 fps:
- Missed beacons (27): most are daytime ambulances whose roof light is visibly lit in only
  a few frames of the track (lit at one or two moments, dim in between), so fewer than
  20 % of the last 25 frames pass; others are night red/blue body flashes and five far
  ambulances 27-41 px wide (one dusk video, PTILKsZUFjY). The vote rule trades these for
  precision; a daytime "few lit frames" case is what training lacks.
- False beacons (7): six in one night video (TNbqU-PmSJ8): cars next to the flashing
  ambulance lit by it (3), a taxi, a white car and a white truck that the ambulance
  classifier also accepted; one taxi in another video. This is the known whole-crop
  weakness, here not removed by the ambulance stage because that stage itself accepted
  the lit cars.

**Process note.** The first run used a stale copy of the test4 labels on the labelling
computer (before the leakage check), so the tracks of the four dropped test4 videos were
counted (128 on). The labels were synchronised with Git and the same rule was run again,
unchanged; only this second run is reported. The first output is kept as
`runs/eval/beacon_test45_v2_stale_labels.json` (accepted, 5 fps: P 0.91, R 0.70).

test4 + test5 have now been used once for FR-07. A beacon_v3 (daytime positives with few
lit frames, night queues with lit neighbours as negatives) needs new held-out videos.
