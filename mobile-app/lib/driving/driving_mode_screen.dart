import 'dart:async';

import 'package:material_ui/material_ui.dart';

import '../alerts/alert_banner.dart';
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

  static IconData _icon(DrivingState state) => switch (state) {
    DrivingState.off => Icons.directions_car,
    DrivingState.connected => Icons.navigation,
    DrivingState.connecting || DrivingState.reconnecting => Icons.sync,
    DrivingState.noPermission ||
    DrivingState.locationLost => Icons.location_off,
    DrivingState.failed => Icons.error_outline,
  };

  @override
  Widget build(BuildContext context) {
    final alert = _controller.alert;
    if (alert != null) {
      return AlertBanner(alert: alert, onEnd: _controller.stop);
    }

    final state = _controller.state;
    final on = _controller.isOn;
    final lastSent = _controller.lastSent;
    final now = (widget.now ?? DateTime.now)();
    final colors = Theme.of(context).colorScheme;
    final text = Theme.of(context).textTheme;
    final (circle, onCircle) = switch (state) {
      DrivingState.connected => (const Color(0xFF2E7D32), Colors.white),
      DrivingState.noPermission ||
      DrivingState.locationLost ||
      DrivingState.failed => (colors.errorContainer, colors.onErrorContainer),
      _ => (colors.surfaceContainerHighest, colors.onSurfaceVariant),
    };

    return Scaffold(
      appBar: AppBar(title: const Text('Sürüş Modu'), centerTitle: true),
      body: SafeArea(
        child: Padding(
          padding: const EdgeInsets.all(24),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              const Spacer(),
              Center(
                child: CircleAvatar(
                  radius: 72,
                  backgroundColor: circle,
                  child: Icon(_icon(state), size: 72, color: onCircle),
                ),
              ),
              const SizedBox(height: 24),
              Text(
                statusText(state),
                textAlign: TextAlign.center,
                style: text.headlineMedium?.copyWith(
                  fontWeight: FontWeight.w700,
                ),
              ),
              const SizedBox(height: 8),
              Text(
                on && lastSent != null
                    ? 'Son gönderim: ${now.difference(lastSent).inSeconds} sn önce'
                    : '',
                textAlign: TextAlign.center,
                style: text.titleMedium?.copyWith(
                  color: colors.onSurfaceVariant,
                ),
              ),
              const Spacer(),
              SizedBox(
                height: 96,
                child: FilledButton(
                  style: FilledButton.styleFrom(
                    backgroundColor: on ? colors.error : colors.primary,
                    foregroundColor: on ? colors.onError : colors.onPrimary,
                    textStyle: text.headlineSmall,
                  ),
                  onPressed: on ? _controller.stop : _controller.start,
                  child: Text(
                    on ? 'Sürüş Modunu Bitir' : 'Sürüş Modunu Başlat',
                  ),
                ),
              ),
              const SizedBox(height: 16),
              Text(
                'Konumunuz yalnızca Sürüş Modu açıkken gönderilir ve sadece son konumunuz '
                'saklanır.',
                textAlign: TextAlign.center,
                style: text.bodyMedium?.copyWith(
                  color: colors.onSurfaceVariant,
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}
