import 'dart:convert';

import 'package:flutter_secure_storage/flutter_secure_storage.dart';
import 'package:http/http.dart' as http;

/// Where the driver token is kept on the phone.
abstract class TokenStore {
  Future<String?> read();
  Future<void> write(String token);
  Future<void> clear();
}

class SecureTokenStore implements TokenStore {
  static const _key = 'atlas_driver_token';
  final _storage = const FlutterSecureStorage();

  @override
  Future<String?> read() => _storage.read(key: _key);

  @override
  Future<void> write(String token) => _storage.write(key: _key, value: token);

  @override
  Future<void> clear() => _storage.delete(key: _key);
}

/// Registers this installation with the backend and returns its driver token.
abstract class Registrar {
  Future<String> register();
}

/// POST /drivers. No name, phone number or e-mail is sent (NFR-21).
class HttpRegistrar implements Registrar {
  HttpRegistrar(this.backendUrl, {http.Client? client})
    : _client = client ?? http.Client();

  final String backendUrl;
  final http.Client _client;

  @override
  Future<String> register() async {
    final response = await _client
        .post(Uri.parse('$backendUrl/drivers'))
        .timeout(const Duration(seconds: 10));
    if (response.statusCode != 201) {
      throw http.ClientException('registration failed: ${response.statusCode}');
    }
    return (jsonDecode(response.body) as Map<String, dynamic>)['token']
        as String;
  }
}

/// The driver token: the stored one, or a new registration when there is none or the
/// backend refused the stored one.
// Implements: NFR-21 rev 1
class Registration {
  Registration(this._store, this._registrar);

  final TokenStore _store;
  final Registrar _registrar;

  Future<String> token() async {
    final stored = await _store.read();
    if (stored != null) return stored;
    final token = await _registrar.register();
    await _store.write(token);
    return token;
  }

  /// The backend refused the token (expired, or the installation was removed).
  Future<void> invalidate() => _store.clear();
}
