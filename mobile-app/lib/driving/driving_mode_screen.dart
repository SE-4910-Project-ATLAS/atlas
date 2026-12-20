import 'dart:async';

import 'package:material_ui/material_ui.dart';

import 'driving_mode_controller.dart';

/// The Driving Mode screen (S4PT-65; FR-28, FR-29): one large button, the connection
/// status and when the last position was sent. Nothing needs to be touched while
/// driving, and no coordinates are shown.
// Implements: FR-28 rev 1
class DrivingModeScreen extends StatefulWidget {
  const DrivingModeScreen({super.key, required this.controller, this.now});

  final DrivingModeController controller;
  final DateTime Function()? now;

  @override
  State<DrivingModeScreen> createState() => _DrivingModeScreenState();
}

class _DrivingModeScreenState extends State<DrivingModeScreen> {
  Timer? _clock; // updates "Son gönderim" every second while Driving Mode is on

  DrivingModeController get _controller => widget.controller;

  @override
  void initState() {
    super.initState();
    _controller.addListener(_changed);
  }

  @override
  void dispose() {
    _controller.removeListener(_changed);
    _clock?.cancel();
    super.dispose();
  }

  void _changed() {
    if (_controller.isOn) {
      _clock ??= Timer.periodic(
        const Duration(seconds: 1),
        (_) => setState(() {}),
      );
    } else {
      _clock?.cancel();
      _clock = null;
    }
    setState(() {});
  }

  static String statusText(DrivingState state) => switch (state) {
    DrivingState.off => 'Kapalı',
    DrivingState.connecting => 'Bağlanıyor',
    DrivingState.connected => 'Bağlı',
    DrivingState.reconnecting => 'Yeniden bağlanıyor',
    DrivingState.noPermission => 'Konum izni yok',
    DrivingState.failed => 'Başlatılamadı',
    DrivingState.locationLost => 'Konum kapalı',
  };

  @override
  Widget build(BuildContext context) {
    final on = _controller.isOn;
    final lastSent = _controller.lastSent;
    final now = (widget.now ?? DateTime.now)();
    final colors = Theme.of(context).colorScheme;

    return Scaffold(
      appBar: AppBar(title: const Text('Sürüş Modu')),
      body: SafeArea(
        child: Padding(
          padding: const EdgeInsets.all(24),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              Center(
                child: Chip(
                  label: Text(statusText(_controller.state)),
                  backgroundColor: switch (_controller.state) {
                    DrivingState.connected => colors.primaryContainer,
                    DrivingState.noPermission ||
                    DrivingState.failed ||
                    DrivingState.locationLost => colors.errorContainer,
                    _ => colors.surfaceContainerHighest,
                  },
                ),
              ),
              const SizedBox(height: 12),
              if (on && lastSent != null)
                Text(
                  'Son gönderim: ${now.difference(lastSent).inSeconds} sn önce',
                  textAlign: TextAlign.center,
                ),
              const Spacer(),
              SizedBox(
                height: 120,
                child: FilledButton(
                  style: FilledButton.styleFrom(
                    backgroundColor: on ? colors.error : colors.primary,
                    foregroundColor: on ? colors.onError : colors.onPrimary,
                    textStyle: Theme.of(context).textTheme.headlineSmall,
                  ),
                  onPressed: on ? _controller.stop : _controller.start,
                  child: Text(
                    on ? 'Sürüş Modunu Bitir' : 'Sürüş Modunu Başlat',
                  ),
                ),
              ),
              const SizedBox(height: 16),
              const Text(
                'Konumunuz yalnızca Sürüş Modu açıkken gönderilir ve sadece son konumunuz '
                'saklanır.',
                textAlign: TextAlign.center,
              ),
              const Spacer(),
            ],
          ),
        ),
      ),
    );
  }
}
