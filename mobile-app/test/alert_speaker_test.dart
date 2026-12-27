// Tests: FR-47 rev 1
import 'package:atlas_mobile/alerts/alert_speaker.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  // The order matters: the first test must run before the binding exists, as main() does.
  test('the speaker can be created before runApp()', () {
    expect(TtsAlertSpeaker.new, returnsNormally);
  });

  test('speaks Turkish through the engine of the phone', () async {
    final calls = <MethodCall>[];
    TestWidgetsFlutterBinding.ensureInitialized().defaultBinaryMessenger
        .setMockMethodCallHandler(const MethodChannel('flutter_tts'), (
          call,
        ) async {
          calls.add(call);
          return 1;
        });

    await TtsAlertSpeaker().speak('Arkanızdan ambulans yaklaşıyor.');

    expect(
      calls.any((c) => c.method == 'setLanguage' && c.arguments == 'tr-TR'),
      isTrue,
    );
    expect(calls.last.method, 'speak');
    expect('${calls.last.arguments}', contains('ambulans yaklaşıyor'));
  });

  test('a phone without a voice does not fail', () async {
    TestWidgetsFlutterBinding.ensureInitialized().defaultBinaryMessenger
        .setMockMethodCallHandler(
          const MethodChannel('flutter_tts'),
          (call) async => throw PlatformException(code: 'no engine'),
        );
    final speaker = TtsAlertSpeaker();

    await speaker.speak('Uyarı');
    await speaker.stop();
  });
}
