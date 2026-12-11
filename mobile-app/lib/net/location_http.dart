import 'dart:convert';

import 'package:http/http.dart' as http;

/// POST /location: one position while the socket is down.
abstract class LocationPoster {
  /// The HTTP status (204 stored, 401 token refused), or 0 if the request failed.
  Future<int> post(String token, Map<String, Object?> position);
}

class HttpLocationPoster implements LocationPoster {
  HttpLocationPoster(this.backendUrl, {http.Client? client})
    : _client = client ?? http.Client();

  final String backendUrl;
  final http.Client _client;

  @override
  Future<int> post(String token, Map<String, Object?> position) async {
    try {
      final response = await _client
          .post(
            Uri.parse('$backendUrl/location'),
            headers: {
              'Authorization': 'Bearer $token',
              'Content-Type': 'application/json',
            },
            body: jsonEncode(
              position,
            ), // in the body, never in the URL (NFR-21)
          )
          .timeout(const Duration(seconds: 5));
      return response.statusCode;
    } catch (_) {
      return 0;
    }
  }
}
