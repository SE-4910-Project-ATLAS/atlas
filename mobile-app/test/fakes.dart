import 'dart:async';

import 'package:atlas_mobile/driver/registration.dart';
import 'package:atlas_mobile/location/location_source.dart';
import 'package:atlas_mobile/net/driver_socket.dart';
import 'package:atlas_mobile/net/location_http.dart';

/// Test doubles for the Driving Mode controller (S4PT-65).

class FakeLocationSource implements LocationSource {
  FakeLocationSource({this.permission = true});

  bool permission;

  /// Thrown by [ensurePermission], as a broken location plugin would.
  Object? error;
  final _fixes = StreamController<Fix>.broadcast();
  bool get listening => _fixes.hasListener;

  @override
  Future<bool> ensurePermission() async {
    if (error case final e?) throw e;
    return permission;
  }

  @override
  Stream<Fix> fixes() => _fixes.stream;

  void emit(Fix fix) => _fixes.add(fix);

  /// The position stream fails, as when the location service is switched off.
  void emitError(Object error) => _fixes.addError(error);
}

class FakeConnection implements DriverConnection {
  final sent = <Map<String, Object?>>[];
  final _done = Completer<int?>();
  bool closedByApp = false;

  @override
  void send(Map<String, Object?> message) => sent.add(message);

  @override
  Future<int?> get done => _done.future;

  @override
  Future<void> close() async {
    closedByApp = true;
    if (!_done.isCompleted) _done.complete(1000);
  }

  /// The server closed the socket or the network dropped.
  void drop([int? code]) {
    if (!_done.isCompleted) _done.complete(code);
  }
}

class FakeConnector implements DriverConnector {
  bool failing = false;

  /// The server accepts the socket and closes it at once (e.g. its database is down).
  bool dropAtOnce = false;
  final connections = <FakeConnection>[];
  int attempts = 0;

  FakeConnection get last => connections.last;

  @override
  Future<DriverConnection> connect() async {
    attempts++;
    if (failing) throw const SocketUnavailable('no network');
    final connection = FakeConnection();
    connections.add(connection);
    if (dropAtOnce) Future.microtask(() => connection.drop(1011));
    return connection;
  }
}

class FakePoster implements LocationPoster {
  int status = 204;
  final posts = <(String, Map<String, Object?>)>[];

  @override
  Future<int> post(String token, Map<String, Object?> position) async {
    posts.add((token, position));
    return status;
  }
}

class MemoryTokenStore implements TokenStore {
  String? token;

  /// When set, clear() waits for it (secure storage is slow).
  Completer<void>? clearGate;

  @override
  Future<String?> read() async => token;

  @override
  Future<void> write(String value) async => token = value;

  @override
  Future<void> clear() async {
    await clearGate?.future;
    token = null;
  }
}

class FakeRegistrar implements Registrar {
  int registrations = 0;

  @override
  Future<String> register() async => 'a.b.token${++registrations}';
}

Fix fix(double lat, double lon, {DateTime? ts}) => Fix(
  lat: lat,
  lon: lon,
  heading: 90,
  speedKmh: 40,
  accuracyM: 5,
  ts: ts ?? DateTime.utc(2026, 12, 6, 10),
);
