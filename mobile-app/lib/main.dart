import 'package:material_ui/material_ui.dart';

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
      theme: ThemeData(colorSchemeSeed: Colors.indigo),
      // Onboarding and route selection come with their own stories (HLF-7).
      home: DrivingModeScreen(controller: controller),
    );
  }
}
