// Tests: FR-14 rev 1
import 'package:atlas_mobile/location/location_source.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  test('a fix becomes an I6 position message', () {
    final fix = Fix(
      lat: 38.4231,
      lon: 27.1428,
      heading: 87.5,
      speedKmh: 42,
      accuracyM: 6.5,
      ts: DateTime.utc(2026, 11, 26, 10, 15, 29, 800),
    );

    expect(fix.toMessage(), {
      'schema_version': 1,
      'msg': 'position',
      'lat': 38.4231,
      'lon': 27.1428,
      'heading': 87.5,
      'speed_kmh': 42.0,
      'accuracy_m': 6.5,
      'ts': '2026-11-26T10:15:29.800Z',
    });
  });

  test('device values outside the I6 ranges are cleaned', () {
    final fix = Fix.fromDevice(
      lat: 38.4,
      lon: 27.1,
      headingDeg: -1, // unknown on some devices
      speedMps: -1,
      accuracyM: -1,
      ts: DateTime.utc(2026, 11, 26, 10),
    );

    expect(fix.heading, 0);
    expect(fix.speedKmh, isNull);
    expect(fix.accuracyM, isNull);
  });

  test('speed is converted from m/s to km/h and heading 360 becomes 0', () {
    final fix = Fix.fromDevice(
      lat: 38.4,
      lon: 27.1,
      headingDeg: 360,
      speedMps: 10,
      accuracyM: 4,
      ts: DateTime.utc(2026, 11, 26, 10),
    );

    expect(fix.heading, 0);
    expect(fix.speedKmh, closeTo(36, 1e-9));
  });

  test('local time is sent as UTC', () {
    final fix = Fix(
      lat: 0,
      lon: 0,
      heading: 0,
      ts: DateTime.utc(2026, 11, 26, 10).toLocal(),
    );

    expect(fix.toMessage()['ts'], '2026-11-26T10:00:00.000Z');
  });
}
