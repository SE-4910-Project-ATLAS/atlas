// Tests: FR-30 rev 1, FR-31 rev 1, FR-47 rev 1
import 'dart:convert';
import 'dart:io';

import 'package:atlas_mobile/alerts/driver_alert.dart';
import 'package:atlas_mobile/driver/registration.dart';
import 'package:atlas_mobile/driving/driving_mode_controller.dart';
import 'package:atlas_mobile/driving/driving_mode_screen.dart';
import 'package:atlas_mobile/net/driver_socket.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';

import 'fakes.dart';

void main() {
  group('messages', () {
    test(
      'the alert example of the contracts is read',
      () {
        final file = File(
          '../contracts/examples/i7-driver-messages.alert.json',
        );
        final message =
            jsonDecode(file.readAsStringSync()) as Map<String, Object?>;

        final alert = DriverAlert.fromMessage(message)!;

        expect(alert.eventId, message['event_id']);
        expect(alert.text, message['text']);
        expect(alert.isEmergencyVehicle, isTrue);
      },
      skip: !File('../contracts/examples/i7-driver-messages.alert.json')
          .existsSync(),
    );

    test('a message without an event_id or a text is not an alert', () {
      expect(
        DriverAlert.fromMessage(alertMessage()..remove('event_id')),
        isNull,
      );
      expect(DriverAlert.fromMessage(alertMessage()..['text'] = ''), isNull);
      expect(DriverAlert.fromMessage(allClearMessage()), isNull);
    });

    test('a frame that is not a JSON object is ignored', () {
      expect(decodeMessage('{"msg":"alert"}'), {'msg': 'alert'});
      expect(decodeMessage('not json'), isNull);
      expect(decodeMessage('[1]'), isNull);
      expect(decodeMessage(<int>[1, 2]), isNull);
    });
  });

  late FakeConnector connector;
  late FakeSpeaker speaker;
  late DrivingModeController controller;

  setUp(() {
    connector = FakeConnector();
    speaker = FakeSpeaker();
    controller = DrivingModeController(
      location: FakeLocationSource(),
      connector: connector,
      poster: FakePoster(),
      registration: Registration(MemoryTokenStore(), FakeRegistrar()),
      speaker: speaker,
    );
  });

  tearDown(() => controller.dispose());

  Future<void> drive(WidgetTester tester) async {
    await tester.pumpWidget(
      MaterialApp(home: DrivingModeScreen(controller: controller)),
    );
    await tester.tap(find.text('Sürüş Modunu Başlat'));
    await tester.pump();
    expect(controller.state, DrivingState.connected);
  }

  Future<void> receive(WidgetTester tester, Map<String, Object?> m) async {
    connector.last.receive(m);
    await tester.pump();
    await tester.pump();
  }

  testWidgets('an alert is shown, spoken and acknowledged without a tap', (
    tester,
  ) async {
    await drive(tester);
    await receive(tester, alertMessage());

    expect(find.text(ambulanceText), findsOneWidget);
    expect(speaker.spoken, [ambulanceText]);
    expect(connector.last.sent.last, {
      'schema_version': 1,
      'msg': 'ack',
      'event_id': eventA,
    });
    await controller.stop();
  });

  testWidgets('a repeated event_id is acknowledged but not spoken again', (
    tester,
  ) async {
    await drive(tester);
    await receive(tester, alertMessage());
    await receive(tester, alertMessage());

    expect(speaker.spoken, [ambulanceText]);
    expect(connector.last.acks, [eventA, eventA]);
    await controller.stop();
  });

  testWidgets('all_clear closes the banner and is spoken', (tester) async {
    await drive(tester);
    await receive(tester, alertMessage());
    await receive(tester, allClearMessage());

    expect(find.text(ambulanceText), findsNothing);
    expect(find.text('Bağlı'), findsOneWidget);
    expect(speaker.spoken.last, allClearText);

    // A late repeat of an incident that has ended does not open the banner again.
    await receive(tester, alertMessage());
    expect(find.text(ambulanceText), findsNothing);
    await controller.stop();
  });

  testWidgets('all_clear of another event leaves the banner open', (
    tester,
  ) async {
    await drive(tester);
    await receive(tester, alertMessage());
    await receive(tester, allClearMessage(eventB));

    expect(find.text(ambulanceText), findsOneWidget);
    expect(speaker.spoken, [ambulanceText]);
    await controller.stop();
  });

  testWidgets('of two alerts the newest is shown, then the older one again', (
    tester,
  ) async {
    const police =
        'Arkanızdan polis aracı yaklaşıyor, güvenli şekilde yol verin.';
    await drive(tester);
    await receive(tester, alertMessage());
    await receive(tester, alertMessage(eventId: eventB, text: police));
    expect(find.text(police), findsOneWidget);
    expect(find.text(ambulanceText), findsNothing);

    await receive(tester, allClearMessage(eventB));
    expect(find.text(ambulanceText), findsOneWidget);
    expect(speaker.spoken, [ambulanceText, police]);
    await controller.stop();
  });

  testWidgets('the banner stays while the socket reconnects', (tester) async {
    await drive(tester);
    await receive(tester, alertMessage());
    connector.last.drop();
    await tester.pump();
    expect(find.text(ambulanceText), findsOneWidget);

    await tester.pump(const Duration(seconds: 2));
    await receive(tester, allClearMessage());
    expect(connector.connections, hasLength(2));
    expect(find.text(ambulanceText), findsNothing);
    await controller.stop();
  });

  testWidgets('ending Driving Mode closes the banner and stops the voice', (
    tester,
  ) async {
    await drive(tester);
    await receive(tester, alertMessage());
    await tester.tap(find.text('Sürüş Modunu Bitir'));
    await tester.pump();

    expect(find.text(ambulanceText), findsNothing);
    expect(find.text('Kapalı'), findsOneWidget);
    expect(speaker.stops, 1);
  });

  testWidgets('the longest text fits on a 5.5" screen', (tester) async {
    tester.view.physicalSize = const Size(360, 640);
    tester.view.devicePixelRatio = 1;
    addTearDown(tester.view.reset);
    final long = List.filled(25, 'ambulans').join(' ').substring(0, 200);

    await drive(tester);
    await receive(tester, alertMessage(text: long));

    expect(tester.takeException(), isNull);
    expect(find.text(long), findsOneWidget);
    final button = tester.getSize(
      find.ancestor(
        of: find.text('Sürüş Modunu Bitir'),
        matching: find.byType(OutlinedButton),
      ),
    );
    expect(button.height, greaterThanOrEqualTo(48)); // NFR-16
    await controller.stop();
  });
}
