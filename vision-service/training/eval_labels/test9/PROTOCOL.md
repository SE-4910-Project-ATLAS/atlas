# test9 protocol (S4PT-69, written 08.12.2026 before any model ran on these recordings)

Purpose: a new held-out set to score, once, the operating point and the classifier chosen
after test2–test8 were used (RESULTS.md 6.6, RESEARCH.md 08.12.2026), on real Turkish
city-camera footage, day and night.

## Source
- İBB camera `ibb-s552` (an urban avenue; stream address only in the git-ignored
  `cameras.local.toml`), blurred recordings made with `app.recording.record`:
  07.12.2026 ~21:12–00:20 and 08.12.2026 20:36 – 09.12.2026 07:30 (local time).
  Clips stay on the local disk (`D:/code/atlas-data/recordings/ibb/ibb-s552_*`), never
  published or committed.
- The training source of the same days is a different camera, `ibb-s713` (a motorway
  bend elsewhere in Istanbul). The scenes share no footage; the same Istanbul
  ambulances may appear on both, as with any two cameras of one city.

## Rules
1. No model is trained, tuned or mined on `ibb-s552`. No classifier is run on it before
   the labels below are committed.
2. Candidate vehicles are proposed without the ambulance classifier: every vehicle
   track of the COCO detector + ByteTrack (the system's own first stage) that lasts at
   least 3 sampled frames gives one tile sheet; the classifier score is not shown on the
   sheets. Each track is judged by eye: `ambulance` (Turkish ambulance, any livery,
   lights on or off), `other`, or `unclear` (scored as ignored).
3. Because ambulances without a detector box cannot be proposed this way, 10 % of the
   clips (chosen by a fixed random seed) are also checked on full-frame contact sheets
   (one frame per 2 s); any ambulance found only there is added and the miss is
   reported.
4. Labels (`labels.json`: positive and ignore intervals per clip, a passage = the
   ambulance track's time ±1 s) are committed before scoring.
5. Systems scored, each once, with nothing changed after seeing the result:
   - v5u + gate, rule `place`, threshold 0.7 (the system scored on test2–test8);
   - v5u + gate, threshold 0.6 (the candidate chosen on development data only);
   - a classifier trained on `ibb-s713` data, if one is chosen on the development bench
     before test9 is scored.
6. Reported: passages found / labelled (recall), alarms on a passage / all alarms
   (precision), false alarms per hour, each with 95 % intervals; day and night apart.
   After scoring, every alarm outside the labels is looked at, as for test2–test8, and
   the audited numbers are reported next to the numbers as made.

## Amendment (08.12.2026, 20:50, still before any model ran on ibb-s552)
A classifier-free pre-filter (share of white pixels in the crop centre) was measured on
the eye-checked development bench tracks to reduce the number of tracks to check. It
dropped 1–2 of 48 day and 5–6 of 49 night ambulance tracks at thresholds 0.05–0.10 and
kept 85–99 % of the hard other tracks, so it is **not used**: losing ambulances before
labelling would inflate recall. Instead the amount of footage is fixed by time, without
looking at it:
- test9 = all `ibb-s552` clips recorded 07.12.2026 21:00 – 08.12.2026 01:00 and
  08.12.2026 21:00 – 09.12.2026 05:00 (local time), about 3 h + 8 h of night, plus, if
  recorded later, 4 h of daylight chosen the same way (fixed clock hours, written down
  before looking).
- Every vehicle track in these clips is checked by eye on sheets that show the crops
  and the time only (no classifier score).

## Amendment 2 (08.12.2026, 22:32, still before any model ran on ibb-s552)
The night recording is ended at 23:30 local instead of 07:30 (project time, decided by the
team, not by looking at the footage). The second window becomes 08.12.2026 21:00 – 23:30,
so test9 is about 3 h + 2.5 h of night (plus the later daylight hours as above). A clip that
cannot be opened or decoded (a recording cut off mid-clip has no index) is left out and
listed in the run log; this is decided by the file, not by its content.

## Amendment 3 (08.12.2026, 22:34, still before any model ran on ibb-s552)
Amendment 2 is withdrawn before it took effect: the recording was not stopped at 23:30. The
second window is again 08.12.2026 21:00 – 09.12.2026 05:00 local (amendment 1), cut short
only if the recording itself ends earlier. The rule on clips that cannot be decoded stays.

## Amendment 4 (08.12.2026, 23:56, still before any model ran on ibb-s552)
The recording is ended at 09.12.2026 00:00 local (project time). The second window becomes
08.12.2026 21:00 – 09.12.2026 00:00, so test9 is about 3 h + 3 h of night. Later ibb-s552
recordings are not part of test9; if used for testing they form a new set under their own
protocol written before any model runs on them.

## Amendment 5 (09.12.2026, written after labelling, before any score was computed)
**Deviation, reported here before scoring.** The candidate tracks (rule 2) were cut with
`atlas_training.trackmine`, which needs a classifier; it was run with every track kept
(no score threshold: all 4 799 tracks of at least 3 sampled frames were proposed, 1 904 of
them with score 0.000), and it wrote a score into each crop's file name. So a classifier did
run on `ibb-s552` before the labels were committed, against rule 1. The scores were not
shown on the sheets, were not read during labelling, and nothing was tuned or chosen with
them; the set of candidates does not depend on them. They are read for the first time when
the systems of rule 5 are scored.

**How `unclear` is scored.** 2 881 of the 4 799 tracks are `unclear` (night, haze, glare,
far). As time intervals they cover about 82 % of the footage, so ignoring their seconds would
hide almost every false alarm. They are therefore not written as ignore intervals.
`labels.json` holds the `ambulance` passages (track time ±1 s) as positive intervals, and as
ignore only the seconds of a vehicle with emergency lights whose body could not be seen.
Numbers "as made" count every alarm outside a positive interval as false. In the audit
(rule 6) each such alarm is matched by eye to its vehicle; alarms on a track labelled
`unclear` are then left out of the audited numbers, and their count is reported.

**Rule 3 (full-frame check).** 10 of the 93 clips were drawn with `random.Random(9).sample`
(`D:/code/atlas-data/labeling/test9_fullframe_clips.txt`) and checked on contact sheets of
one frame per 2 s (`atlas_training.timesheet --every 2`; for the last 4 clips the same sheets were made by reading frames in order, because seeking in these recordings was too slow). Result: no ambulance passage missed by the candidate tracks. One addition: in 201030Z the labelled ambulance shows only its far beacon at 173-199.8 s before its tracks start; those seconds are written as ignore. Beacon-only seconds in the other 83 clips were not looked for; an alarm on them counts as false as made and is settled in the audit.

**Size.** The 93 clips hold 2.6 h of night footage (the recorder kept only parts of the two windows; no daylight hours were recorded). The eye check found 5 ambulance passages in them. Every
interval on 5 passages is wide; test9 is reported as a weak check, not as a measurement of
NFR-04.
