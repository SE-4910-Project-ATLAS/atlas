import 'package:atlas_mobile/driver/registration.dart';
import 'package:atlas_mobile/driving/driving_mode_controller.dart';
import 'package:atlas_mobile/main.dart';
import 'package:flutter_test/flutter_test.dart';

import 'fakes.dart';

void main() {
  testWidgets('App starts on the Driving Mode screen, switched off', (
    WidgetTester tester,
  ) async {
    final controller = DrivingModeController(
      location: FakeLocationSource(),
      connector: FakeConnector(),
      poster: FakePoster(),
      registration: Registration(MemoryTokenStore(), FakeRegistrar()),
      speaker: FakeSpeaker(),
    );
    addTearDown(controller.dispose);

    await tester.pumpWidget(AtlasApp(controller: controller));

    expect(find.text('Sürüş Modu'), findsOneWidget);
    expect(find.text('Sürüş Modunu Başlat'), findsOneWidget);
  });
}
