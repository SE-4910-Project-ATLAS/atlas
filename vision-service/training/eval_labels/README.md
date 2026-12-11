# Held-out labels (S4PT-52, S4PT-69)

Time-interval labels of the held-out test videos and the eye check of the camera alarms,
used for the numbers in `RESULTS.md` (Sections 6 and 7). They contain video IDs, seconds
and notes only; the videos themselves are kept outside Git and are never published.

| File | Content |
| --- | --- |
| `test2/labels.json` | test2 (14 videos), labels as made on 21.11.2026; no change after the audit |
| `test3/labels.json` | test3 (35 videos), labels as made on 23.11.2026 |
| `test3/labels_audited.json` | test3 after every alarm outside the labels was looked at: missed ambulances added as positive, one unclear night van as ignored |
| `test4/labels.json` | test4 (S4PT-69, 28 videos, 24 with an ambulance; 1 excluded), labels as made on 01.12.2026 |
| `test5/labels.json` | test5 (S4PT-69, 66 videos, 33 with an ambulance; 8 excluded: re-uploads, animations, foreign footage), labels as made on 02.12.2026; videos of one event share a `group` |
| `test6/labels.json` | test6 (S4PT-69, 31 videos from non-news sources: street filming, dashcams, emergency-vehicle spotters; 29 with an ambulance; 2 excluded: ambulance cannot be told apart), labels as made on 04.12.2026; leakage check found no shared footage |
| `test7/labels.json` | test7 (S4PT-69, final test of the improved model: 25 videos, mostly non-news sources (street filming, dashcams, motorbike cameras, hospital entrances, filmed from inside an ambulance); 18 with an ambulance, 7 without; 1 excluded by the leakage check), labels as made on 04.12.2026 and committed before any model was run on these videos |
| `test8/labels.json` | test8 (S4PT-69, check of the false-alarm fix chosen on dev3: 16 videos at first, first 10 minutes of motorbike, scooter and car cameras, day and night, police checks and beacon cars, four local-news clips (three after the leakage drop); 7 with an ambulance, 9 without at first; 1 excluded: filmed from the seat of a motorcycle ambulance), labels as made on 06.12.2026 and committed before any model was run on these videos. Leakage check done the same day: 1 more video dropped (same footage as a training video), so 15 are scored: 7 with an ambulance, 8 without |
| `test4/labels_audited.json`, `test5/…`, `test6/…`, `test7/…` | test4–test6 (04.12.2026) and test7 (05.12.2026) after every alarm of the chosen rule outside the labels was looked at: missed ambulances added as positive |
| `test8/labels_audited.json` | test8 after the alarm checks of 06.12 (v5g) and 08.12 (v5u + gate): ambulances seen in alarms outside the labels added as positive |
| `test9/PROTOCOL.md`, `test9/labels.json` | test9 (S4PT-69): 93 night clips (2.6 h) of İBB camera ibb-s552, protocol written before the footage was looked at; every vehicle track (4 799) judged by eye on sheets without scores, 10 % of clips also checked frame by frame; 5 ambulance passages. Labels committed 09.12.2026 before any score was computed (amendment 5: unclear tracks are settled in the audit, not as ignore intervals) |
| `s69_alarm_review.csv` | The 88 alarm spans of test4–test6 and the 44 of test7 checked by eye, with the verdict (ambulance / false) and a note |
| `fa/alarm_review.csv` | Every alarm on the 5 h İzmir camera recording, checked by eye (`atlas_training.report --reviewed`) |

The rule of each label set is written in its `_rule` field. Compare `test3/labels.json`
and `test3/labels_audited.json` to see what was relabelled.
