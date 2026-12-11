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

/// An open I6 socket.
abstract class DriverConnection {
  void send(Map<String, Object?> message);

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
    // The backend sends nothing on /ws/driver yet (I7 alerts come later); listening is
    // what notices the close.
    _channel.stream.listen(
      (_) {},
      onDone: () => _complete(_channel.closeCode),
      onError: (_) => _complete(null),
      cancelOnError: true,
    );
  }

  final WebSocketChannel _channel;
  final _done = Completer<int?>();

  void _complete(int? code) {
    if (!_done.isCompleted) _done.complete(code);
  }

  @override
  void send(Map<String, Object?> message) =>
      _channel.sink.add(jsonEncode(message));

  @override
  Future<int?> get done => _done.future;

  @override
  Future<void> close() => _channel.sink.close(1000);
}
