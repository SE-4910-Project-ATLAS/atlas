# Vision weight files

There is one row for each weight file that the vision service uses or may use. The
public demo loads only the weights marked "yes" under "Publishable". This comes from
the technical decision on the repository licence (S4PT-60, 01.12.2026): the repository
is AGPL-3.0, and the question of whether weights trained on YouTube videos may be
shared is waiting for the advisor's answer.

Weights are never committed (see `.gitignore`). The SHA-256 values of downloaded
weights are in `weights/manifest.json`.

| Weight file | Task | Base model | Training data | Licence | Publishable |
| --- | --- | --- | --- | --- | --- |
| `weights/yolo11s.pt` | Vehicle detector (stage S2) | Ultralytics YOLO11s | COCO (annotations CC BY 4.0; images under the terms of their Flickr owners) | AGPL-3.0 | Yes (unchanged Ultralytics release) |
| `runs/cls/crops_v5g/weights/best.pt` | Ambulance classifier (stage S4, S4PT-52) | `yolo11s-cls.pt` (ImageNet-pretrained) | Roboflow Universe crops (CC BY 4.0) and crops from Turkish YouTube videos | AGPL-3.0 | Waiting for the advisor (YouTube data) |
| `runs/cls/beacon_v2_crop/weights/best.pt` | Beacon on/off (stage S5, S4PT-68) | `yolo11s-cls.pt` (ImageNet-pretrained) | Crops from Turkish YouTube videos only | AGPL-3.0 | Waiting for the advisor (YouTube data) |
| `weights/smarttrafficai.pt` | Comparison only (S4PT-52) | Ultralytics YOLO | Unknown (third party) | Repository MIT; weights AGPL-3.0 | No (not ours; not used in the service) |

The plate and person detectors of the recording tool (S4PT-51) are listed on the
Confluence page "Recorded Test Footage (S4PT-51)".

Notes:

- Exporting a model to ONNX or another format does not change its licence. An
  exported copy keeps the licence and the "Publishable" value of its row.
- `yolo11s-cls.pt` is pretrained on ImageNet. ImageNet allows its images only for
  non-commercial research and education. A student project fits this, but the use must
  be checked again before any commercial use.
- The demo can do without the YouTube-trained weights, but only with a weaker
  classifier. For the ambulance classifier, a version trained only on the CC BY crops
  would have to be trained and measured again. Beacon detection has no openly
  licensed training data yet, so without beacon_v2_crop the demo cannot apply FR-08.
