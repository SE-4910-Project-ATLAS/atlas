# Mobile App

Driver mobile application for Android and iOS: onboarding, alert preferences, route selection, Driving Mode, voice alerts and trip summary (HLF-7).

**Jira epic:** S4PT-30 Mobile App

## Setup

The app is a Flutter project (Flutter 3.50.0, Dart 3.14.0). It is not part of Docker
Compose: it runs on a phone or an emulator and talks to the backend started with
`docker compose up` in the repository root.

With Flutter installed locally (https://docs.flutter.dev/get-started/install):

```bash
cd mobile-app
flutter pub get
flutter run          # on a connected phone or a running emulator
flutter test
```

On an Android emulator the backend on the host is reachable at `http://10.0.2.2:8000`;
on a physical phone use the IP address of the machine that runs Docker Compose.
The iOS app is built on macOS with Xcode (SR-11).

**Without a local Flutter installation**, the project can be checked and an Android debug
APK built in Docker. The image is pinned to 3.44.0 and only provides the
Android SDK and build tools; the first run downloads Flutter 3.50.0 into a Docker volume:

```bash
docker run --rm -v atlas-flutter-3.50.0:/sdk -v "$PWD:/w" -w /w ghcr.io/cirruslabs/flutter:3.44.0 bash -c '
  [ -x /sdk/flutter/bin/flutter ] || curl -sSL https://storage.googleapis.com/flutter_infra_release/releases/stable/linux/flutter_linux_3.50.0-stable.tar.xz | tar xJ -C /sdk
  git config --global --add safe.directory "*"; export PATH=/sdk/flutter/bin:$PATH
  flutter test && flutter build apk --debug'
```

The APK is written to `build/app/outputs/flutter-apk/app-debug.apk`.

## Driving Mode (S4PT-65)

The app opens on the Driving Mode screen: one large button ("Sürüş Modunu Başlat" /
"Sürüş Modunu Bitir"), the connection status and the time of the last position sent. No
coordinates are shown.

- The first time Driving Mode is started, the app registers itself with `POST /drivers`
  and keeps the driver token in the phone's secure storage (`flutter_secure_storage`). No
  account, name or phone number is needed.
- While Driving Mode is on, the latest GPS position is sent every 5 s on the WebSocket
  `/ws/driver` (I6, `contracts/schemas/i6-driver-location.schema.json`). If the socket
  drops, the app reconnects after 1, 2, 4 … at most 30 s and sends the positions by
  `POST /location` in the meantime. Ending Driving Mode sends `driving_mode_off`, which
  deletes the position on the backend, and stops the GPS (FR-29).
- If starting fails on the phone itself (for example the location service throws), the
  status shows "Başlatılamadı" and the start button comes back, instead of staying on
  "Bağlanıyor".
- If the position stream fails during a drive (for example the location service is
  switched off), Driving Mode ends: the app sends `driving_mode_off`, stops the GPS and
  shows "Konum kapalı" with the start button (S4PT-78).
- On Android a foreground service with the notification "ATLAS Sürüş Modu açık" keeps the
  positions coming while the screen is locked. iOS has the location texts and the
  `location` background mode in `Info.plist`, but it has not been built or tried yet (no
  Mac in the team, SR-11).
- **Alerts (S4PT-76).** An I7 `alert` on the same socket is acknowledged at once (`ack`),
  shown on the full screen and read aloud in Turkish with the text-to-speech engine of the
  phone (`flutter_tts`, Android and iOS); no tap is needed. An event is played once; a
  repeat is only acknowledged. `all_clear` closes the alert and is read aloud. If the
  `all_clear` is sent while the phone has no connection, it is lost and the alert stays
  until Driving Mode is ended. Alerts through FCM (I8) are not built yet.
- The code: `lib/alerts/`, `lib/driving/` (controller and screen), `lib/location/`, `lib/net/` (socket and
  `POST /location`), `lib/driver/` (registration), `lib/config.dart`.

The backend addresses are set at build time. The defaults reach `docker compose up` on the
development machine from the Android emulator; debug builds allow plain `http`/`ws` for
this. For the demo behind Caddy:

```bash
flutter run --dart-define=BACKEND_URL=https://<domain>/api --dart-define=DRIVER_SOCKET_URL=wss://<domain>/ws/driver
```

**On a phone** in the same Wi-Fi as the computer that runs Docker Compose, build with the
address of that computer (Windows: `ipconfig`), here `192.168.1.5`, and install the APK:

```bash
flutter build apk --debug --dart-define=BACKEND_URL=http://192.168.1.5:8000 --dart-define=DRIVER_SOCKET_URL=ws://192.168.1.5:8000/ws/driver
```

The same `--dart-define` options can be added to the build in Docker above. The address is
fixed in the APK, so build again when it changes. First open `http://192.168.1.5:8000/health` in
the browser of the phone. If it keeps loading, the firewall of the computer blocks it: on
Windows, set your own home Wi-Fi to "Private network" (Windows blocks Docker on public
networks). Do not do this in a public or school network; use the hotspot of a phone there.

The alerts are read aloud with the text-to-speech engine of the phone, which needs a Turkish
voice (Android: install "Speech Recognition & Synthesis" of Google, choose it as the preferred
engine and download Turkish).

`pubspec.lock` is the lock file; always commit it together with `pubspec.yaml`.
