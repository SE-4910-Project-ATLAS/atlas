// Short alert sound of the dashboard (FR-36), made with the Web Audio API, so no sound file
// is needed. Browsers allow sound only after the user has interacted with the page; the
// login click counts. If the browser still blocks it, the card is shown without the sound.

let context = null;

// Implements: FR-36 rev 1
export function playAlertSound() {
  try {
    context ??= new AudioContext();
    if (context.state === 'suspended') {
      context.resume().catch(() => {});
    }
    const start = context.currentTime;
    // Two short tones, 880 Hz then 660 Hz.
    [880, 660].forEach((frequency, i) => {
      const oscillator = context.createOscillator();
      const gain = context.createGain();
      const at = start + i * 0.18;
      oscillator.frequency.value = frequency;
      gain.gain.setValueAtTime(0.0001, at);
      gain.gain.exponentialRampToValueAtTime(0.3, at + 0.02);
      gain.gain.exponentialRampToValueAtTime(0.0001, at + 0.16);
      oscillator.connect(gain).connect(context.destination);
      oscillator.start(at);
      oscillator.stop(at + 0.17);
    });
  } catch {
    // No audio in this browser: the card is still shown.
  }
}
