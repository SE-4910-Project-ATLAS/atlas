/// Addresses and timing of the driver app (S4PT-65).
///
/// Set with --dart-define. The defaults reach a backend on the development machine from
/// the Android emulator. For the demo behind Caddy:
/// `--dart-define=BACKEND_URL=https://DOMAIN/api` and
/// `--dart-define=DRIVER_SOCKET_URL=wss://DOMAIN/ws/driver`.
library;

/// Base of the REST API: POST $backendUrl/drivers and POST $backendUrl/location.
const backendUrl = String.fromEnvironment(
  'BACKEND_URL',
  defaultValue: 'http://10.0.2.2:8000',
);

/// The I6 WebSocket.
const driverSocketUrl = String.fromEnvironment(
  'DRIVER_SOCKET_URL',
  defaultValue: 'ws://10.0.2.2:8000/ws/driver',
);

/// How often the position is sent in Driving Mode (plan decision K2).
const positionInterval = Duration(seconds: 5);
