# Third-party licences

ATLAS is licensed under the GNU Affero General Public License, version 3 or later
(`AGPL-3.0-or-later`, see [LICENSE](LICENSE)). This file lists the third-party models,
datasets, data sources and main libraries that ATLAS uses, and their licences.

The licence was chosen in the technical decision of 01.12.2026 (S4PT-60, Confluence page
"2026-12-01 Technical Decision – Repository Licence"). Add a row here in the same Pull
Request that adds a new model, dataset or data source.

## Models and weights

Model weights are never committed to Git. They are loaded from a configured path or
downloaded on the first run.

| Model | Used in | Licence | Published by us |
| --- | --- | --- | --- |
| [Ultralytics YOLO11](https://docs.ultralytics.com/) (library) | `vision-service/training/`, vision service | AGPL-3.0 (or the paid Ultralytics Enterprise licence) | – |
| YOLO11s vehicle detector, pre-trained on COCO | vision service (S4PT-52, S4PT-61) | AGPL-3.0 (Ultralytics weights); COCO annotations CC BY 4.0, the COCO images keep the terms of their Flickr owners | No, downloaded from Ultralytics |
| Ambulance crop classifier v5u, three seeds (YOLO11s-cls, fine-tuned by us; replaces v5g in the service since S4PT-89) | vision service (S4PT-69, S4PT-89) | AGPL-3.0 | No: partly trained on YouTube crops (see "Open question" below) |
| Beacon crop classifier `beacon_v2_crop` (YOLO11s-cls, fine-tuned by us) | vision service (S4PT-68) | AGPL-3.0 | No: trained on YouTube crops only |
| [RF-DETR Nano](https://github.com/roboflow/rf-detr), COCO "person" (ONNX file from open-image-models) | recording tool, blurring (S4PT-51) | Apache-2.0 | No, downloaded from upstream |
| YOLOv9 tiny 384 plate detector (ONNX file from [open-image-models](https://github.com/ankandrew/open-image-models)) | recording tool, blurring (S4PT-51) | No licence stated for the weights; treated as GPL-3.0 (upstream YOLOv9). GPL-3.0 can be combined with AGPL-3.0 (section 13 of both licences). | No, downloaded from upstream |
| [DINOv2 ViT-S/14](https://github.com/facebookresearch/dinov2) (`vit_small_patch14_dinov2.lvd142m`, loaded with timm from the Hugging Face Hub) | `vision-service/training/`: leakage check (`leakcheck.py`) and a candidate ambulance classifier, fine-tuned (`finetune.py`) or as a linear probe (`probe.py`, `embedprobe.py`); not in the vision service | Apache-2.0 | No |
| [SmartTrafficAI](https://github.com/AmanAgrawalAI/SmartTrafficAI) weights | `vision-service/training/`, comparison only | Repository MIT; the weights carry AGPL-3.0 metadata | No |

Exporting a model to ONNX or another format does not change its licence. Only the RF-DETR
Nano, Small, Medium and Large detection models of RF-DETR are Apache-2.0; other RF-DETR
models are under the Roboflow Platform Model License and must not be used.

**Open question.** Whether the weights trained on YouTube crops may be used in a public
demo under AGPL-3.0 is asked to the advisor. Until it is answered, the public demo uses
only weights trained on openly licensed data.

## Datasets and data sources

| Source | Used for | Licence | Notes |
| --- | --- | --- | --- |
| Roboflow Universe datasets (Emergency_Vehicles_Detection, special_vehicles_small_ds, emergency_vehicles-night, van-2s73c) | training and testing | CC BY 4.0 | Attribution in [`vision-service/training/README.md`](vision-service/training/README.md#data-and-licences) |
| Turkish traffic and news videos (YouTube) | training crops, tests | Standard YouTube licence | Local use only; never committed or published; models trained on them are not published |
| Traffic camera streams (İZUM İzmir, İBB İstanbul) | live input, recordings | Third-party streams; terms of use not verified | Not part of the repository and not redistributed. Stream addresses are never committed. |
| [OpenStreetMap](https://www.openstreetmap.org/copyright) road network (Overpass API) | road network of the pilot area, warning zone (S4PT-63) | ODbL 1.0 | Imported into the database, not committed (the SUMO network of the simulation is committed, see the next row). Show the attribution "© OpenStreetMap contributors" wherever map data is shown (dashboard map: S4PT-66). |
| [OpenStreetMap](https://www.openstreetmap.org/copyright) data of the Göztepe – Güzelyalı area (OSM API, 19.11.2026), converted with `netconvert` | SUMO road network `simulation/goztepe/goztepe.net.xml` (S4PT-55, S4PT-71) | ODbL 1.0 | Committed as a derived database. Attribution "© OpenStreetMap contributors" in [`simulation/README.md`](simulation/README.md); the original `goztepe.osm.xml` is attached to the S4PT-55 Confluence page, not committed. |
| [OpenStreetMap](https://www.openstreetmap.org/copyright) map tiles (`tile.openstreetmap.org`) | background of the dashboard camera map (S4PT-66) | Map data ODbL 1.0; tiles used under the [OSMF Tile Usage Policy](https://operations.osmfoundation.org/policies/tiles/) | Loaded by the operator's browser, not stored. The map shows "© OpenStreetMap contributors". The policy allows normal interactive viewing (a valid Referer is required, so do not set a strict Referrer-Policy); heavy use can be blocked and needs another tile server. |
| Recorded test footage (S4PT-51) | tests, camera replay (S4PT-64) | Our own blurred recordings of the camera streams | Not part of the repository and not published; stored outside Git and deleted after 30 days (`data-infra/README.md`) |

## Main libraries

| Library | Used in | Licence |
| --- | --- | --- |
| FastAPI, Pydantic | backend, vision service | MIT |
| Starlette, Uvicorn | backend, vision service | BSD-3-Clause |
| NumPy | vision service | BSD-3-Clause |
| OpenCV (`opencv-python-headless`) | vision service, recording tool | Apache-2.0 |
| ONNX Runtime, open-image-models | recording tool | MIT |
| protobuf | recording tool | BSD-3-Clause |
| jsonschema, referencing | `contracts/` tests, backend (message validation, S4PT-62) | MIT |
| redis (redis-py) | backend (event consumer, S4PT-62), vision service (event publisher, S4PT-61) | MIT |
| psycopg 3 (`psycopg[binary]`) | backend | LGPL-3.0-only; the binary package bundles libpq (PostgreSQL License) |
| PyJWT | backend (dashboard login token, S4PT-66) | MIT |
| wsproto | backend (WebSocket support of uvicorn, S4PT-66) | MIT |
| PyTorch | `vision-service/training/`, vision service in the GPU image (`INSTALL_MODELS=true`, S4PT-61) | BSD-3-Clause |
| [timm](https://github.com/huggingface/pytorch-image-models), huggingface-hub, safetensors | `vision-service/training/` (DINOv2 models) | Apache-2.0 |
| scikit-learn (with SciPy, joblib, threadpoolctl) | `vision-service/training/` (logistic regression of `probe.py` and `embedprobe.py`) | BSD-3-Clause |
| [lap](https://github.com/gatagat/lap) | ByteTrack association in the vision service (`requirements-models.txt`, S4PT-61) and in `vision-service/training/` | BSD-2-Clause |
| NVIDIA CUDA libraries (cuDNN, cuBLAS and others) that come with the PyTorch wheels | vision service in the GPU image (`INSTALL_MODELS=true`, S4PT-61), `vision-service/training/` | NVIDIA software licence (not open source). Installed when the image is built, only with `INSTALL_MODELS=true`; not redistributed by us. |
| React, Vite, `@vitejs/plugin-react` | dashboard | MIT |
| Leaflet | dashboard (camera map, S4PT-66) | BSD-2-Clause |
| Flutter, material_ui, cupertino_icons | mobile app | BSD-3-Clause, BSD-3-Clause, MIT |
| geolocator | mobile app (Driving Mode positions, S4PT-65) | MIT |
| Google Play services location (`com.google.android.gms:play-services-location` 21.2.0, pulled in by `geolocator_android` 5.2.1) | mobile app on Android (Driving Mode positions, S4PT-65) | Android Software Development Kit License (Google's own terms, not open source). Downloaded from Google's Maven repository when the APK is built and bundled into the APK; not committed. |
| http, web_socket_channel, flutter_secure_storage | mobile app (I6 socket, POST /location, driver token, S4PT-65) | BSD-3-Clause |
| flutter_tts | mobile app (spoken alerts, S4PT-76) | MIT |
| clock | mobile app (time source of the Driving Mode controller, S4PT-65) | Apache-2.0 |
| fake_async | mobile app tests only (S4PT-65) | Apache-2.0 |
| Eclipse SUMO 1.28 (`sumo`, `sumo-gui`) with its Python packages `traci` and `sumolib` | `simulation/` (S4PT-71) | EPL-2.0 OR GPL-2.0-or-later. Installed separately on the developer's machine (S4PT-55 note), not committed or redistributed. |

The full list of packages and their exact versions is in the lock files of each
sub-system (`requirements.txt`, `package-lock.json`, `pubspec.lock`).

## Infrastructure

These run as separate containers in `compose.yaml` and are not part of the ATLAS code.

| Component | Used for | Licence |
| --- | --- | --- |
| PostgreSQL with PostGIS (`postgis/postgis` image) | database | PostgreSQL License; PostGIS GPL-2.0-or-later |
| Redis 8 | event stream between the services | RSALv2, SSPLv1 or AGPL-3.0, at the user's choice; we use it under AGPL-3.0 |
| Caddy | reverse proxy | Apache-2.0 |

## Not added yet

- **Routing engine and map data:** the licences of the routing engine chosen in S4PT-54
  and of its map data are checked before routing code is added to the repository.
