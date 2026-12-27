import 'package:material_ui/material_ui.dart';

import 'alerts/alert_speaker.dart';
import 'config.dart';
import 'driver/registration.dart';
import 'driving/driving_mode_controller.dart';
import 'driving/driving_mode_screen.dart';
import 'location/location_source.dart';
import 'net/driver_socket.dart';
import 'net/location_http.dart';

void main() {
  final controller = DrivingModeController(
    location: GeolocatorLocationSource(),
    connector: WebSocketDriverConnector(Uri.parse(driverSocketUrl)),
    poster: HttpLocationPoster(backendUrl),
    registration: Registration(SecureTokenStore(), HttpRegistrar(backendUrl)),
    speaker: TtsAlertSpeaker(),
    interval: positionInterval,
  );
  runApp(AtlasApp(controller: controller));
}

class AtlasApp extends StatelessWidget {
  const AtlasApp({super.key, required this.controller});

  final DrivingModeController controller;

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'ATLAS',
      debugShowCheckedModeBanner: false,
      // Dark: less glare in the car at night, and the red alert stands out.
      theme: ThemeData(
        colorScheme: ColorScheme.fromSeed(
          seedColor: Colors.indigo,
          brightness: Brightness.dark,
        ),
      ),
      // Onboarding and route selection come with their own stories (HLF-7).
      home: DrivingModeScreen(controller: controller),
    );
  }
}
