// Tests: FR-28 rev 1, FR-29 rev 1
import 'package:atlas_mobile/driver/registration.dart';
import 'package:atlas_mobile/driving/driving_mode_controller.dart';
import 'package:atlas_mobile/driving/driving_mode_screen.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';

import 'fakes.dart';

void main() {
  late FakeLocationSource location;
  late FakeConnector connector;
  late DrivingModeController controller;
  var now = DateTime.utc(2026, 12, 6, 10);

  setUp(() {
    location = FakeLocationSource();
    connector = FakeConnector();
    now = DateTime.utc(2026, 12, 6, 10);
    controller = DrivingModeController(
      location: location,
      connector: connector,
      poster: FakePoster(),
      registration: Registration(MemoryTokenStore(), FakeRegistrar()),
      speaker: FakeSpeaker(),
      now: () => now,
    );
  });

  tearDown(() => controller.dispose());

  Future<void> show(WidgetTester tester) => tester.pumpWidget(
    MaterialApp(
      home: DrivingModeScreen(controller: controller, now: () => now),
    ),
  );

  testWidgets('off: the start button and the status Kapalı', (tester) async {
    await show(tester);

    expect(find.text('Sürüş Modunu Başlat'), findsOneWidget);
    expect(find.text('Kapalı'), findsOneWidget);
    expect(find.textContaining('Son gönderim'), findsNothing);
  });

  testWidgets('the button starts and stops Driving Mode', (tester) async {
    await show(tester);

    await tester.tap(find.text('Sürüş Modunu Başlat'));
    await tester.pump();
    expect(controller.state, DrivingState.connected);
    expect(find.text('Bağlı'), findsOneWidget);
    expect(find.text('Sürüş Modunu Bitir'), findsOneWidget);

    await tester.tap(find.text('Sürüş Modunu Bitir'));
    await tester.pump();
    expect(controller.state, DrivingState.off);
    expect(connector.last.sent.last['msg'], 'driving_mode_off');
    expect(find.text('Sürüş Modunu Başlat'), findsOneWidget);
  });

  testWidgets('shows how long ago the last position was sent', (tester) async {
    await show(tester);
    await tester.tap(find.text('Sürüş Modunu Başlat'));
    await tester.pump();
    location.emit(fix(38.4, 27.1));
    await tester.pump(const Duration(seconds: 5)); // one position sent

    now = now.add(const Duration(seconds: 3));
    await tester.pump(const Duration(seconds: 1));

    expect(find.text('Son gönderim: 3 sn önce'), findsOneWidget);
    expect(
      find.textContaining('38.4'),
      findsNothing,
    ); // no coordinates on screen

    await tester.tap(find.text('Sürüş Modunu Bitir'));
    await tester.pump();
  });

  testWidgets('a lost connection shows Yeniden bağlanıyor', (tester) async {
    await show(tester);
    await tester.tap(find.text('Sürüş Modunu Başlat'));
    await tester.pump();
    connector.failing = true;

    connector.last.drop();
    await tester.pump();

    expect(find.text('Yeniden bağlanıyor'), findsOneWidget);
    await tester.tap(find.text('Sürüş Modunu Bitir'));
    await tester.pump();
  });

  testWidgets('without permission: Konum izni yok and the start button', (
    tester,
  ) async {
    location.permission = false;
    await show(tester);

    await tester.tap(find.text('Sürüş Modunu Başlat'));
    await tester.pump();

    expect(find.text('Konum izni yok'), findsOneWidget);
    expect(find.text('Sürüş Modunu Başlat'), findsOneWidget);
  });

  testWidgets('when starting fails: Başlatılamadı and the start button', (
    tester,
  ) async {
    location.error = StateError('no plugin');
    await show(tester);

    await tester.tap(find.text('Sürüş Modunu Başlat'));
    await tester.pump();

    expect(find.text('Başlatılamadı'), findsOneWidget);
    expect(find.text('Sürüş Modunu Başlat'), findsOneWidget);
  });

  testWidgets(
    'when the location stream fails while driving: Konum kapalı and the '
    'start button',
    (tester) async {
      await show(tester);

      await tester.tap(find.text('Sürüş Modunu Başlat'));
      await tester.pump();
      expect(find.text('Sürüş Modunu Bitir'), findsOneWidget);

      location.emitError(StateError('location service off'));
      await tester.pump();

      expect(find.text('Konum kapalı'), findsOneWidget);
      expect(find.text('Sürüş Modunu Başlat'), findsOneWidget);
    },
  );
}
