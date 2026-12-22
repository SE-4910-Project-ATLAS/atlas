// Tests: FR-29 rev 1, NFR-17 rev 1
import 'dart:async';

import 'package:atlas_mobile/driver/registration.dart';
import 'package:atlas_mobile/driving/driving_mode_controller.dart';
import 'package:fake_async/fake_async.dart';
import 'package:flutter_test/flutter_test.dart';

import 'fakes.dart';

class Harness {
  final location = FakeLocationSource();
  final connector = FakeConnector();
  final poster = FakePoster();
  final store = MemoryTokenStore();
  final registrar = FakeRegistrar();
  late final controller = DrivingModeController(
    location: location,
    connector: connector,
    poster: poster,
    registration: Registration(store, registrar),
    interval: const Duration(seconds: 5),
  );

  /// The GPS reports a new fix every second, as on the road.
  void driving(FakeAsync time) {
    var n = 0;
    location.emit(fix(38.40, 27.10));
    Timer.periodic(const Duration(seconds: 1), (t) {
      if (!location.listening) return t.cancel();
      location.emit(fix(38.40 + ++n / 10000, 27.10));
    });
  }

  List<Map<String, Object?>> get positions => [
    for (final c in connector.connections)
      ...c.sent.where((m) => m['msg'] == 'position'),
  ];
}

void main() {
  test('sends a position every interval while on, after auth', () {
    fakeAsync((time) {
      final h = Harness();
      h.controller.start();
      time.flushMicrotasks();
      h.driving(time);

      time.elapse(const Duration(seconds: 25));

      final sent = h.connector.last.sent;
      expect(sent.first, {
        'schema_version': 1,
        'msg': 'auth',
        'token': 'a.b.token1',
      });
      expect(h.positions, hasLength(5));
      expect(h.positions.first['lat'] as double, closeTo(38.40, 0.01));
      expect(h.controller.state, DrivingState.connected);
      expect(h.controller.lastSent, isNotNull);
    });
  });

  test('sends nothing before start and after stop', () {
    fakeAsync((time) {
      final h = Harness();
      time.elapse(const Duration(seconds: 30));
      expect(h.connector.attempts, 0);
      expect(h.location.listening, isFalse);

      h.controller.start();
      time.flushMicrotasks();
      h.location.emit(fix(38.40, 27.10));
      time.elapse(const Duration(seconds: 5));
      h.controller.stop();
      time.flushMicrotasks();
      final count = h.positions.length;

      time.elapse(const Duration(seconds: 60));

      expect(h.positions.length, count);
      expect(h.connector.last.sent.last['msg'], 'driving_mode_off');
      expect(h.connector.last.closedByApp, isTrue);
      expect(h.location.listening, isFalse);
      expect(h.poster.posts, isEmpty);
      expect(h.connector.attempts, 1); // no reconnect after stop
      expect(h.controller.state, DrivingState.off);
    });
  });

  test('reconnects with backoff after the socket drops', () {
    fakeAsync((time) {
      final h = Harness();
      h.controller.start();
      time.flushMicrotasks();
      h.connector.failing = true;
      h.connector.last.drop();
      time.flushMicrotasks();
      expect(h.controller.state, DrivingState.reconnecting);

      final attemptsAt = <int>[];
      for (var s = 1; s <= 7; s++) {
        time.elapse(const Duration(seconds: 1));
        attemptsAt.add(h.connector.attempts);
      }

      // first try 1 s after the drop, then 2 s and 4 s later (1, 3, 7 s)
      expect(attemptsAt, [2, 2, 3, 3, 3, 3, 4]);
    });
  });

  test('the wait between attempts stops growing at 30 s', () {
    fakeAsync((time) {
      final h = Harness();
      h.controller.start();
      time.flushMicrotasks();
      h.connector.failing = true;
      h.connector.last.drop();
      time.elapse(
        const Duration(seconds: 1 + 2 + 4 + 8 + 16 + 30),
      ); // 6 failed tries
      final before = h.connector.attempts;

      time.elapse(const Duration(seconds: 30));

      expect(h.connector.attempts, before + 1);
    });
  });

  test(
    'posts over HTTP while disconnected and stops posting after reconnect',
    () {
      fakeAsync((time) {
        final h = Harness();
        h.controller.start();
        time.flushMicrotasks();
        h.location.emit(fix(38.40, 27.10));
        h.connector.failing = true;
        h.connector.last.drop();
        time.flushMicrotasks();

        time.elapse(const Duration(seconds: 5));
        expect(h.poster.posts, hasLength(1));
        expect(h.poster.posts.single.$1, 'a.b.token1');
        expect(h.poster.posts.single.$2['msg'], 'position');

        h.connector.failing = false;
        time.elapse(
          const Duration(seconds: 10),
        ); // reconnects within 1 + 2 + 4 s
        final posted = h.poster.posts.length;
        time.elapse(const Duration(seconds: 20));

        expect(h.poster.posts.length, posted);
        expect(h.controller.state, DrivingState.connected);
        expect(
          h.connector.last.sent.where((m) => m['msg'] == 'position'),
          isNotEmpty,
        );
      });
    },
  );

  test('a refused token is replaced by a new registration', () {
    fakeAsync((time) {
      final h = Harness();
      h.controller.start();
      time.flushMicrotasks();

      h.connector.last.drop(4001);
      time.elapse(const Duration(seconds: 1));

      expect(h.registrar.registrations, 2);
      expect(h.connector.last.sent.first['token'], 'a.b.token2');
    });
  });

  test('no permission: state noPermission and nothing sent', () {
    fakeAsync((time) {
      final h = Harness()..location.permission = false;
      h.controller.start();
      time.elapse(const Duration(seconds: 30));

      expect(h.controller.state, DrivingState.noPermission);
      expect(h.connector.attempts, 0);
      expect(h.poster.posts, isEmpty);
      expect(h.location.listening, isFalse);
    });
  });

  test(
    'a failing location service: state failed, nothing sent, start again',
    () {
      fakeAsync((time) {
        final h = Harness()..location.error = StateError('no plugin');
        h.controller.start();
        time.elapse(const Duration(seconds: 30));

        expect(h.controller.state, DrivingState.failed);
        expect(h.controller.isOn, isFalse);
        expect(h.connector.attempts, 0);
        expect(h.location.listening, isFalse);

        h.location.error = null;
        h.controller.start();
        time.flushMicrotasks();
        expect(h.controller.state, DrivingState.connected);
        h.controller.stop();
        time.flushMicrotasks();
      });
    },
  );

  test(
    'a position stream error while driving: Konum kapalı, ticker and socket stop, '
    'start again',
    () {
      fakeAsync((time) {
        final h = Harness();
        h.controller.start();
        time.flushMicrotasks();
        h.driving(time);
        time.elapse(const Duration(seconds: 12));
        final before = h.positions.length;
        final connection = h.connector.last;
        expect(before, greaterThan(0));

        h.location.emitError(StateError('location service off'));
        time.flushMicrotasks();

        expect(h.controller.state, DrivingState.locationLost);
        expect(h.controller.isOn, isFalse);
        expect(connection.closedByApp, isTrue);
        expect(connection.sent.last['msg'], 'driving_mode_off');
        expect(h.location.listening, isFalse);

        // Nothing more is sent, over the socket or by POST, and nothing reconnects.
        time.elapse(const Duration(seconds: 60));
        expect(h.positions.length, before);
        expect(h.poster.posts, isEmpty);
        expect(h.connector.attempts, 1);

        // The driver starts again.
        h.controller.start();
        time.flushMicrotasks();
        expect(h.controller.state, DrivingState.connected);
        expect(h.connector.attempts, 2);
        h.controller.stop();
        time.flushMicrotasks();
      });
    },
  );

  test('a position stream error while reconnecting also ends Driving Mode', () {
    fakeAsync((time) {
      final h = Harness();
      h.controller.start();
      time.flushMicrotasks();
      h.connector.failing = true;
      h.connector.last.drop();
      time.flushMicrotasks();
      expect(h.controller.state, DrivingState.reconnecting);

      h.location.emitError(StateError('location service off'));
      time.elapse(const Duration(seconds: 60));

      expect(h.controller.state, DrivingState.locationLost);
      expect(h.connector.attempts, 1); // no further attempt after the error
    });
  });

  test('sends the latest fix only', () {
    fakeAsync((time) {
      final h = Harness();
      h.controller.start();
      time.flushMicrotasks();
      h.location.emit(fix(38.40, 27.10));
      h.location.emit(fix(38.41, 27.11));
      h.location.emit(fix(38.42, 27.12));

      time.elapse(const Duration(seconds: 5));

      expect(h.positions, hasLength(1));
      expect(h.positions.single['lat'], 38.42);
    });
  });

  test('nothing is sent before the first fix', () {
    fakeAsync((time) {
      final h = Harness();
      h.controller.start();
      time.elapse(const Duration(seconds: 15));

      expect(h.positions, isEmpty);
      expect(h.poster.posts, isEmpty);
    });
  });

  test('the token is stored and used again on the next start', () {
    fakeAsync((time) {
      final h = Harness();
      h.controller.start();
      time.flushMicrotasks();
      h.controller.stop();
      time.flushMicrotasks();
      h.controller.start();
      time.flushMicrotasks();

      expect(h.registrar.registrations, 1);
      expect(h.store.token, 'a.b.token1');
    });
  });

  test('a socket the server closes at once is retried with growing waits', () {
    fakeAsync((time) {
      final h = Harness();
      h.connector.dropAtOnce = true;
      h.controller.start();
      time.flushMicrotasks();

      final attemptsAt = <int>[];
      for (var s = 1; s <= 7; s++) {
        time.elapse(const Duration(seconds: 1));
        attemptsAt.add(h.connector.attempts);
      }

      expect(attemptsAt, [2, 2, 3, 3, 3, 3, 4]); // 1, 3, 7 s: not every second
    });
  });

  test('stop while a refused token is being removed stays off', () {
    fakeAsync((time) {
      final h = Harness();
      h.controller.start();
      time.flushMicrotasks();
      final gate = h.store.clearGate = Completer<void>();

      h.connector.last.drop(4001);
      time.flushMicrotasks();
      h.controller.stop();
      time.flushMicrotasks();
      gate.complete();
      time.elapse(const Duration(seconds: 60));

      expect(h.controller.state, DrivingState.off);
      expect(h.controller.isOn, isFalse);
      expect(h.connector.attempts, 1);
    });
  });

  test('an old fix is not sent again and again', () {
    fakeAsync((time) {
      final h = Harness();
      h.controller.start();
      time.flushMicrotasks();
      h.location.emit(fix(38.40, 27.10)); // then no fix (tunnel)

      time.elapse(const Duration(seconds: 30));

      expect(h.positions, hasLength(2)); // at 5 s and 10 s, not later
    });
  });
}
