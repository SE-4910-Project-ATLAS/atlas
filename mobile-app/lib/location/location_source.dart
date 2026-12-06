import 'dart:async';

import 'package:flutter/foundation.dart';
import 'package:geolocator/geolocator.dart';

/// One GPS fix, in the units and ranges of the I6 `position` message.
class Fix {
  const Fix({
    required this.lat,
    required this.lon,
    required this.heading,
    this.speedKmh,
    this.accuracyM,
    required this.ts,
  });

  /// A fix from the device: speed in m/s, and the values a device reports when it does
  /// not know them (negative heading, speed or accuracy) are cleaned.
  factory Fix.fromDevice({
    required double lat,
    required double lon,
    required double headingDeg,
    required double speedMps,
    required double accuracyM,
    required DateTime ts,
  }) {
    final heading = headingDeg.isFinite && headingDeg >= 0
        ? headingDeg % 360
        : 0.0;
    return Fix(
      lat: lat,
      lon: lon,
      heading: heading,
      speedKmh: speedMps.isFinite && speedMps >= 0 ? speedMps * 3.6 : null,
      accuracyM: accuracyM.isFinite && accuracyM >= 0 ? accuracyM : null,
      ts: ts,
    );
  }

  final double lat;
  final double lon;
  final double heading;
  final double? speedKmh;
  final double? accuracyM;
  final DateTime ts;

  /// The I6 `position` message (contracts/schemas/i6-driver-location.schema.json).
  // Implements: FR-14 rev 1
  Map<String, Object?> toMessage() => {
    'schema_version': 1,
    'msg': 'position',
    'lat': lat,
    'lon': lon,
    'heading': heading,
    'speed_kmh': speedKmh,
    'accuracy_m': accuracyM,
    'ts': ts.toUtc().toIso8601String(),
  };
}

/// Where the positions come from. Listening to [fixes] starts the GPS; cancelling the
/// subscription stops it.
abstract class LocationSource {
  /// Asks for location permission if needed; false if the driver refused it.
  Future<bool> ensurePermission();

  Stream<Fix> fixes();
}

/// The device's GPS through the geolocator package. On Android a foreground service with
/// a notification keeps the positions coming while the screen is locked (FR-29).
class GeolocatorLocationSource implements LocationSource {
  @override
  Future<bool> ensurePermission() async {
    if (!await Geolocator.isLocationServiceEnabled()) return false;
    var permission = await Geolocator.checkPermission();
    if (permission == LocationPermission.denied) {
      permission = await Geolocator.requestPermission();
    }
    return permission == LocationPermission.whileInUse ||
        permission == LocationPermission.always;
  }

  @override
  Stream<Fix> fixes() {
    final settings = defaultTargetPlatform == TargetPlatform.android
        ? AndroidSettings(
            accuracy: LocationAccuracy.high,
            intervalDuration: const Duration(seconds: 5),
            foregroundNotificationConfig: const ForegroundNotificationConfig(
              notificationTitle: 'ATLAS Sürüş Modu açık',
              notificationText:
                  'Konumunuz yalnızca Sürüş Modu açıkken gönderilir.',
              enableWakeLock: false,
            ),
          )
        : AppleSettings(
            accuracy: LocationAccuracy.high,
            activityType: ActivityType.automotiveNavigation,
            pauseLocationUpdatesAutomatically: false,
            showBackgroundLocationIndicator: true,
            allowBackgroundLocationUpdates: true,
          );
    return Geolocator.getPositionStream(locationSettings: settings).map(
      (p) => Fix.fromDevice(
        lat: p.latitude,
        lon: p.longitude,
        headingDeg: p.heading,
        speedMps: p.speed,
        accuracyM: p.accuracy,
        ts: p.timestamp,
      ),
    );
  }
}
