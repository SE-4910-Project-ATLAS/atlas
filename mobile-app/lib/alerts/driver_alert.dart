/// Spoken when an incident has ended (FR-47); the backend sends no text with `all_clear`.
const allClearText = 'Uyarı sona erdi.';

/// An I7 `alert` (contracts/schemas/i7-driver-messages.schema.json).
class DriverAlert {
  const DriverAlert({
    required this.eventId,
    required this.type,
    required this.text,
  });

  /// Null if [message] is not an alert that can be shown.
  static DriverAlert? fromMessage(Map<String, Object?> message) {
    if (message['msg'] != 'alert') return null;
    final eventId = message['event_id'];
    final type = message['type'];
    final text = message['text'];
    if (eventId is! String || type is! String || text is! String) return null;
    if (eventId.isEmpty || text.isEmpty) return null;
    return DriverAlert(eventId: eventId, type: type, text: text);
  }

  final String eventId;
  final String type;

  /// The Turkish text of the backend (FR-46), shown and spoken as it is.
  final String text;

  bool get isEmergencyVehicle => type == 'emergency_vehicle';
}
