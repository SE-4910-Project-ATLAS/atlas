import 'dart:async';
import 'dart:math' as math;

import 'package:clock/clock.dart';
import 'package:flutter/foundation.dart';

import '../alerts/alert_speaker.dart';
import '../alerts/driver_alert.dart';
import '../driver/registration.dart';
import '../location/location_source.dart';
import '../net/driver_socket.dart';
import '../net/location_http.dart';

enum DrivingState {
  off,
  connecting,
  connected,
  reconnecting,
  noPermission,

  /// Starting failed on the phone itself (e.g. the location service threw).
  failed,

  /// The position stream broke during a drive (e.g. the location service was switched
  /// off). Driving Mode is off; the driver can start it again (S4PT-78).
  locationLost,
}

/// Driving Mode (S4PT-65; I6, FR-29, NFR-17, NFR-21).
///
/// While on, the latest fix is sent every [interval] on /ws/driver. When the socket drops
/// it is opened again after 1, 2, 4 … at most 30 s, and meanwhile the position goes by
/// POST /location. Nothing is sent and the GPS is off while Driving Mode is off. A fix is
/// sent only while it is at most two intervals old (by the phone's own receive time), so a
/// position from before a tunnel is not reported as current.
// Implements: FR-29 rev 1, NFR-17 rev 1, NFR-21 rev 1
class DrivingModeController extends ChangeNotifier {
  DrivingModeController({
    required this._location,
    required this._connector,
    required this._poster,
    required this._registration,
    required this._speaker,
    this.interval = const Duration(seconds: 5),
    DateTime Function()? now,
  }) : _now = now ?? clock.now;

  static const unauthorized = 4001;
  static const firstRetry = Duration(seconds: 1);
  static const maxRetry = Duration(seconds: 30);

  final LocationSource _location;
  final DriverConnector _connector;
  final LocationPoster _poster;
  final Registration _registration;
  final AlertSpeaker _speaker;
  final Duration interval;
  final DateTime Function() _now;

  DrivingState _state = DrivingState.off;
  DrivingState get state => _state;

  DateTime? _lastSent;

  /// When a position last left the phone (shown as "Son gönderim").
  DateTime? get lastSent => _lastSent;

  bool get isOn =>
      _state != DrivingState.off &&
      _state != DrivingState.noPermission &&
      _state != DrivingState.failed &&
      _state != DrivingState.locationLost;

  final _alerts = <DriverAlert>[]; // open alerts, the newest last
  final _seen = <String>{}; // event_ids already played (D3)

  /// The alert to show, or null. It closes with the `all_clear` of its event.
  DriverAlert? get alert => _alerts.lastOrNull;

  StreamSubscription<Fix>? _fixes;
  Fix? _latest;
  DateTime? _latestAt; // when the app received _latest
  Timer? _ticker;
  Timer? _retry;
  Timer?
  _stable; // resets the backoff once a socket stayed open for one interval
  Duration _retryWait = firstRetry;
  DriverConnection? _connection;
  String? _token;
  int _run = 0; // a new number for every start(), so late callbacks of a run are ignored

  Future<void> start() async {
    if (isOn) return;
    final run = ++_run;
    _setState(DrivingState.connecting);
    final bool permitted;
    try {
      permitted = await _location.ensurePermission();
    } catch (_) {
      // Without this the screen would stay on "Bağlanıyor" with no reason given.
      if (run == _run) _setState(DrivingState.failed);
      return;
    }
    if (!permitted) {
      if (run == _run) _setState(DrivingState.noPermission);
      return;
    }
    if (run != _run) return; // stopped while asking
    _fixes = _location.fixes().listen((fix) {
      _latest = fix;
      _latestAt = _now();
    }, onError: (Object _) => _onPositionError(run));
    _ticker = Timer.periodic(interval, (_) => _send());
    _retryWait = firstRetry;
    await _connect(run);
  }

  Future<void> stop() async {
    if (!isOn) {
      _run++;
      _setState(DrivingState.off);
      return;
    }
    await _shutDown(DrivingState.off);
  }

  /// The position stream failed while driving (S4PT-78): stop the ticker and the GPS,
  /// tell the server that no positions follow, and leave Driving Mode on "Konum kapalı"
  /// so the driver can start it again.
  Future<void> _onPositionError(int run) async {
    if (run != _run || !isOn) return;
    await _shutDown(DrivingState.locationLost);
  }

  /// Ends the run: timers and GPS stop, the socket gets `driving_mode_off` and is closed.
  Future<void> _shutDown(DrivingState finalState) async {
    _run++;
    _ticker?.cancel();
    _retry?.cancel();
    _stable?.cancel();
    final fixes = _fixes;
    _fixes = null;
    _latest = null;
    _latestAt = null;
    final connection = _connection;
    _connection = null;
    _alerts.clear();
    _setState(finalState);
    unawaited(_speaker.stop());
    unawaited(fixes?.cancel()); // stops the GPS
    if (connection != null) {
      connection.send({
        'schema_version': 1,
        'msg': 'driving_mode_off',
        'ts': _now().toUtc().toIso8601String(),
      });
      await connection.close();
    }
  }

  Future<void> _connect(int run) async {
    try {
      final token = _token = await _registration.token();
      final connection = await _connector.connect();
      if (run != _run) {
        await connection.close();
        return;
      }
      connection.send({'schema_version': 1, 'msg': 'auth', 'token': token});
      _connection = connection;
      connection.messages.listen((message) {
        if (run == _run) _onMessage(connection, message);
      });
      _stable?.cancel();
      _stable = Timer(interval, () => _retryWait = firstRetry);
      _setState(DrivingState.connected);
      unawaited(
        connection.done.then((code) => _onClosed(run, connection, code)),
      );
    } catch (_) {
      if (run == _run) _scheduleRetry(run);
    }
  }

  /// An I7 message (S4PT-76). Every alert is acknowledged at once, before it is shown, so
  /// that the backend does not send it again through FCM (D3); it is played once per event.
  // Implements: FR-30 rev 1, FR-31 rev 1, FR-47 rev 1
  void _onMessage(DriverConnection connection, Map<String, Object?> message) {
    final alert = DriverAlert.fromMessage(message);
    if (alert != null) {
      connection.send({
        'schema_version': 1,
        'msg': 'ack',
        'event_id': alert.eventId,
      });
      if (!_seen.add(alert.eventId)) return;
      _alerts.add(alert);
      notifyListeners();
      unawaited(_speaker.speak(alert.text));
    } else if (message['msg'] == 'all_clear') {
      final before = _alerts.length;
      _alerts.removeWhere((a) => a.eventId == message['event_id']);
      if (_alerts.length == before) return;
      notifyListeners();
      // Another alert is still open: "the alert has ended" would be misleading.
      if (_alerts.isEmpty) unawaited(_speaker.speak(allClearText));
    }
  }

  Future<void> _onClosed(
    int run,
    DriverConnection connection,
    int? code,
  ) async {
    if (run != _run || !identical(connection, _connection)) return;
    _connection = null;
    _stable?.cancel(); // closed too soon: keep the backoff growing
    if (code == unauthorized) {
      _token = null;
      await _registration.invalidate();
      if (run != _run) return; // stopped meanwhile
    }
    _scheduleRetry(run);
  }

  void _scheduleRetry(int run) {
    if (run != _run) return;
    _setState(DrivingState.reconnecting);
    final wait = _retryWait;
    _retryWait = Duration(
      seconds: math.min(_retryWait.inSeconds * 2, maxRetry.inSeconds),
    );
    _retry?.cancel();
    _retry = Timer(wait, () {
      if (run == _run) _connect(run);
    });
  }

  Future<void> _send() async {
    final fix = _latest;
    final at = _latestAt;
    if (fix == null || at == null) return;
    // No new fix for two intervals (tunnel, GPS lost): send nothing.
    if (_now().difference(at) > interval * 2) return;
    final message = fix.toMessage();
    final connection = _connection;
    if (connection != null) {
      connection.send(message);
      _markSent();
      return;
    }
    final token = _token;
    if (token == null) return;
    final run = _run;
    final status = await _poster.post(token, message);
    if (run != _run) return;
    if (status == 204) {
      _markSent();
    } else if (status == 401) {
      _token = null;
      await _registration.invalidate();
    }
  }

  void _markSent() {
    _lastSent = _now();
    notifyListeners();
  }

  void _setState(DrivingState state) {
    if (_state == state) return;
    _state = state;
    notifyListeners();
  }

  @override
  void dispose() {
    _run++;
    _ticker?.cancel();
    _retry?.cancel();
    _stable?.cancel();
    _fixes?.cancel();
    _connection?.close();
    unawaited(_speaker.stop());
    super.dispose();
  }
}
