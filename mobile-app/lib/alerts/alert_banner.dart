import 'package:material_ui/material_ui.dart';

import 'driver_alert.dart';

/// The full-screen, high-contrast alert (FR-30). It needs no tap: it closes with the
/// `all_clear` (FR-31). Driving Mode can still be ended from here.
// Implements: FR-30 rev 1
class AlertBanner extends StatelessWidget {
  const AlertBanner({super.key, required this.alert, required this.onEnd});

  final DriverAlert alert;
  final VoidCallback onEnd;

  static const _red = Color(0xFFB71C1C);
  static const _amber = Color(0xFFFFC107);

  @override
  Widget build(BuildContext context) {
    final emergency = alert.isEmergencyVehicle;
    final background = emergency ? _red : _amber;
    final foreground = emergency ? Colors.white : Colors.black;

    return Scaffold(
      backgroundColor: background,
      body: SafeArea(
        child: Padding(
          padding: const EdgeInsets.all(24),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              Expanded(
                child: LayoutBuilder(
                  // Long texts are scaled down instead of being cut off.
                  builder: (context, box) => FittedBox(
                    fit: BoxFit.scaleDown,
                    child: SizedBox(
                      width: box.maxWidth,
                      child: Column(
                        mainAxisSize: MainAxisSize.min,
                        children: [
                          Container(
                            width: 136,
                            height: 136,
                            decoration: BoxDecoration(
                              color: foreground,
                              shape: BoxShape.circle,
                            ),
                            child: Icon(
                              emergency
                                  ? Icons.emergency
                                  : Icons.warning_rounded,
                              size: 92,
                              color: background,
                            ),
                          ),
                          const SizedBox(height: 28),
                          Text(
                            emergency ? 'ACİL DURUM ARACI' : 'DİKKAT',
                            textAlign: TextAlign.center,
                            style: TextStyle(
                              color: foreground,
                              fontSize: 22,
                              fontWeight: FontWeight.w700,
                              letterSpacing: 2,
                            ),
                          ),
                          const SizedBox(height: 16),
                          Semantics(
                            liveRegion: true,
                            child: Text(
                              alert.text,
                              textAlign: TextAlign.center,
                              style: TextStyle(
                                color: foreground,
                                fontSize: 36,
                                height: 1.2,
                                fontWeight: FontWeight.w800,
                              ),
                            ),
                          ),
                        ],
                      ),
                    ),
                  ),
                ),
              ),
              const SizedBox(height: 16),
              Text(
                'Uyarı kendiliğinden kapanır.',
                textAlign: TextAlign.center,
                style: TextStyle(color: foreground, fontSize: 16),
              ),
              const SizedBox(height: 16),
              OutlinedButton(
                style: OutlinedButton.styleFrom(
                  foregroundColor: foreground,
                  side: BorderSide(color: foreground, width: 2),
                  minimumSize: const Size.fromHeight(56),
                  textStyle: Theme.of(context).textTheme.titleLarge,
                ),
                onPressed: onEnd,
                child: const Text('Sürüş Modunu Bitir'),
              ),
            ],
          ),
        ),
      ),
    );
  }
}
