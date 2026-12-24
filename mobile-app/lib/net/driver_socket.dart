import 'dart:async';
import 'dart:convert';

import 'package:web_socket_channel/web_socket_channel.dart';

/// The socket could not be opened.
class SocketUnavailable implements Exception {
  const SocketUnavailable(this.reason);
  final String reason;

  @override
  String toString() => 'SocketUnavailable: $reason';
}

/// A text frame as a JSON object; null for anything else.
Map<String, Object?>? decodeMessage(Object? frame) {
  if (frame is! String) return null;
  try {
    final data = jsonDecode(frame);
    return data is Map<String, Object?> ? data : null;
  } on FormatException {
    return null;
  }
}

/// An open I6/I7 socket.
abstract class DriverConnection {
  void send(Map<String, Object?> message);

  /// The I7 messages of the backend (`alert`, `all_clear`); listen to it once.
  Stream<Map<String, Object?>> get messages;

  /// Completes with the close code (4001: token refused; null: the network dropped).
  Future<int?> get done;

  Future<void> close();
}

abstract class DriverConnector {
  /// Opens a new socket; throws [SocketUnavailable] if it cannot.
  Future<DriverConnection> connect();
}

/// /ws/driver through web_socket_channel. The position is sent only in messages, never
/// in the URL (NFR-21).
class WebSocketDriverConnector implements DriverConnector {
  WebSocketDriverConnector(
    this.uri, {
    this.timeout = const Duration(seconds: 10),
  });

  final Uri uri;
  final Duration timeout;

  @override
  Future<DriverConnection> connect() async {
    final channel = WebSocketChannel.connect(uri);
    try {
      await channel.ready.timeout(timeout);
    } catch (error) {
      unawaited(channel.sink.close());
      throw SocketUnavailable(error.runtimeType.toString());
    }
    return _WebSocketConnection(channel);
  }
}

class _WebSocketConnection implements DriverConnection {
  _WebSocketConnection(this._channel) {
    // Listening is also what notices the close.
    _channel.stream.listen(
      (frame) {
        final message = decodeMessage(frame);
        if (message != null) _messages.add(message);
      },
      onDone: () => _complete(_channel.closeCode),
      onError: (_) => _complete(null),
      cancelOnError: true,
    );
  }

  final WebSocketChannel _channel;
  final _done = Completer<int?>();
  final _messages = StreamController<Map<String, Object?>>();

  void _complete(int? code) {
    if (!_done.isCompleted) _done.complete(code);
    unawaited(_messages.close());
  }

  @override
  Stream<Map<String, Object?>> get messages => _messages.stream;

  @override
  void send(Map<String, Object?> message) =>
      _channel.sink.add(jsonEncode(message));

  @override
  Future<int?> get done => _done.future;

  @override
  Future<void> close() => _channel.sink.close(1000);
}
