import 'package:flutter_tts/flutter_tts.dart';

/// Reads the alerts aloud (FR-30, FR-47).
abstract class AlertSpeaker {
  /// Speaks [text]; a text that is still being spoken is cut off.
  Future<void> speak(String text);

  Future<void> stop();
}

/// The text-to-speech engine of the phone, in Turkish (Android and iOS). A phone without
/// a voice still shows the banner, so errors are not passed on.
// Implements: FR-47 rev 1
class TtsAlertSpeaker implements AlertSpeaker {
  // Created with the first alert: FlutterTts needs the Flutter binding, which does not
  // exist yet when main() creates the speaker.
  late final _tts = FlutterTts();
  Future<void>? _ready;

  Future<void> _setUp() async {
    await _tts.setLanguage('tr-TR');
    await _tts.setVolume(1);
  }

  @override
  Future<void> speak(String text) async {
    try {
      await (_ready ??= _setUp());
      await _tts.stop();
      await _tts.speak(text);
    } catch (_) {
      _ready = null; // try the set-up again with the next alert
    }
  }

  @override
  Future<void> stop() async {
    try {
      await _tts.stop();
    } catch (_) {
      // Nothing was being spoken.
    }
  }
}
