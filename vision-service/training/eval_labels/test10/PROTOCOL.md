# test10 protocol (S4PT-69, written 09.12.2026 before any recording of it was made)

Purpose: a new held-out set on one Turkish city camera where an ambulance's body can be
seen, day and night, to score once (a) NFR-04 recall and precision per passage and (b)
NFR-05 false alarms per hour over 24 h of one camera running without breaks. test2–test9
and the 134 ibb-s258 clips of 05–06.12 have all been used and stay closed.

## Source
- One İBB camera, `ibb-s9` (a lit multi-lane avenue, vehicles pass close to the camera; stream address only in the
  git-ignored `cameras.local.toml`). It is chosen from one still frame per camera, by how
  close and well lit the road is, before any of its footage is recorded; cameras whose
  footage was used for training, mining or choosing (ibb-s269, ibb-s713, ibb-s258 day clips)
  are not chosen, nor ibb-s552 (test9).
- Recorded and blurred with `app.recording.record` (blurring on the CPU, as for ibb-s552,
  no ambulance counter, so no classifier runs while recording),
  5-min clips, kept on the local disk only (`D:/code/atlas-data/recordings/ibb/`), never
  published or committed.
- test10 = all clips recorded 10.12.2026 01:00 – 11.12.2026 01:00 local time (the first full
  hour after the recording starts, for 24 h), fixed by the clock and written down before
  the recording starts. Chosen 09.12.2026 23:58 from one night still of each of 16 cameras
  (ibb-s12 and ibb-s744 gave no frame); ibb-s270 (lit, little traffic), ibb-s408 and
  ibb-s573 (far, blurred) were the other candidates. A clip that cannot be
  decoded is left out and listed; this is decided by the file, not by its content. If the
  recording breaks, the hours lost are reported and not replaced by looking for others.

## Rules
1. No model is trained, tuned or mined on these clips, and no classifier is run on them
   before `labels.json` is committed.
2. Candidates are cut without a classifier: `atlas_training.trackmine --blind` (COCO
   detector + ByteTrack only; every vehicle track of at least 3 sampled frames; no score
   in file names or sheets). Each track is judged by eye: `ambulance` (Turkish ambulance,
   any livery, lights on or off), `other` or `unclear`.
3. 10 % of the clips, drawn with `random.Random(10).sample`, are also checked on full-frame
   sheets (one frame per 2 s); an ambulance found only there is added and the miss reported.
4. Labels: positive intervals = ambulance track time ± 1 s; ignore intervals only for the
   seconds of a vehicle with emergency lights whose body cannot be seen. `unclear` tracks
   are not ignore intervals; alarms on them count as false "as made" and are settled in the
   audit (as test9 amendment 5).
5. Systems scored, each once, nothing changed after seeing a result (place memory carried
   from clip to clip, as on a camera that records without breaks):
   - S1: v5u 3-seed ensemble + gate, rule `place`, threshold 0.7 (the system of test2–test8);
   - S2: S1 + static-place memory (`static_seconds` 120, `static_move` 0.5, `static_window`
     6 h; RESEARCH 09.12.2026), fixed here before any test10 footage exists;
   - S3: the DINOv2 fine-tuned ensemble + gate at 0.7, only if it is adopted on development
     data (dev, dev3, Sarıyer, ibb-s258 day clips; speed against NFR-02) before test10 is
     scored; otherwise not scored.
6. Reported: passages found / labelled (recall), alarms on a passage / all alarms
   (precision), false alarms per hour with 95 % intervals; day and night apart. Every alarm
   outside the labels is then looked at and the audited numbers are given next to the
   numbers as made. NFR-05 (at most 0.125/h) is shown only if the 24 h hold no false alarm
   (rule of three: 95 % upper bound 3 / 24 h = 0.125/h); otherwise the measured rate and its
   interval are reported.
