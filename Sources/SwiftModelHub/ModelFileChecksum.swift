import CryptoKit
import Foundation

public enum ModelDownloadIntegrityError: Error, LocalizedError, Equatable {
  case invalidChecksum
  case missingChecksum
  case checksumMismatch(file: String, expected: String, actual: String)

  public var errorDescription: String? {
    switch self {
    case .invalidChecksum: "The download checksum is invalid."
    case .missingChecksum: "Hugging Face did not provide a valid file checksum."
    case .checksumMismatch(let file, let expected, let actual):
      "Checksum mismatch for \(file). Expected \(expected), received \(actual). Retry the download."
    }
  }
}

enum ModelFileChecksum: Sendable, Equatable {
  case sha256(String)
  case gitBlobSHA1(String)

  init(sha256: String) throws {
    guard Self.validHex(sha256, length: 64) else {
      throw ModelDownloadIntegrityError.invalidChecksum
    }
    self = .sha256(sha256.lowercased())
  }

  static func validHex(_ value: String, length: Int) -> Bool {
    value.utf8.count == length
      && value.utf8.allSatisfy {
        (48...57).contains($0) || (65...70).contains($0) || (97...102).contains($0)
      }
  }

  var digest: String {
    switch self {
    case .sha256(let value), .gitBlobSHA1(let value): value
    }
  }

  func verify(_ url: URL, displayName: String? = nil) throws {
    let actual: String
    switch self {
    case .sha256: actual = try Self.hash(url, using: SHA256())
    case .gitBlobSHA1:
      let bytes = try url.resourceValues(forKeys: [.fileSizeKey]).fileSize
      guard let bytes else { throw ModelAssetError.invalidResponse }
      var hash = Insecure.SHA1()
      hash.update(data: Data("blob \(bytes)\0".utf8))
      actual = try Self.hash(url, using: hash)
    }
    guard actual == digest else {
      throw ModelDownloadIntegrityError.checksumMismatch(
        file: displayName ?? url.lastPathComponent, expected: digest, actual: actual)
    }
  }

  private static func hash<H: HashFunction>(_ url: URL, using initial: H) throws -> String {
    let file = try FileHandle(forReadingFrom: url)
    defer { try? file.close() }
    var hash = initial
    while true {
      try Task.checkCancellation()
      let count = try autoreleasepool {
        guard let data = try file.read(upToCount: 4 * 1024 * 1024), !data.isEmpty else {
          return 0
        }
        hash.update(data: data)
        return data.count
      }
      if count == 0 { break }
    }
    try Task.checkCancellation()
    return hash.finalize().map { String(format: "%02x", $0) }.joined()
  }

  static func fromHuggingFace(_ url: URL, configuration: URLSessionConfiguration = .ephemeral)
    async throws -> Self?
  {
    try await ModelFileMetadata.fromHuggingFace(url, configuration: configuration)?.checksum
  }

  /// Hub host regardless of scheme: canonical hosts, `hf.co`, and
  /// `*.huggingface.co` subdomains. Fail-closed checks use this so a
  /// plaintext `http://` Hub URL cannot downgrade to unverified.
  static func isHubHost(_ url: URL) -> Bool {
    guard var host = url.host?.lowercased() else { return false }
    while host.hasSuffix(".") { host.removeLast() }
    return host == "huggingface.co" || host == "hf.co" || host.hasSuffix(".huggingface.co")
  }

  /// HTTPS Hub URL — the shape actually fetched for metadata.
  static func isHubURL(_ url: URL) -> Bool {
    url.scheme == "https" && isHubHost(url)
  }

  /// A Hub `/resolve/<revision>/<path>` download URL — the shape whose HEAD
  /// response carries the file's digest in `X-Linked-Etag`.
  static func isHubResolveURL(_ url: URL) -> Bool {
    guard isHubURL(url),
      let resolve = url.pathComponents.firstIndex(of: "resolve"),
      resolve > 1, url.pathComponents.count > resolve + 2
    else { return false }
    return true
  }

  /// Verifies without occupying the canvas actor's executor: hashing a
  /// multi-gigabyte model is seconds of synchronous file IO, so it runs
  /// detached with caller cancellation forwarded into the chunk loop.
  func verify(offActor url: URL, displayName: String? = nil) async throws {
    let checksum = self
    let task = Task.detached(priority: .utility) {
      try checksum.verify(url, displayName: displayName)
    }
    try await withTaskCancellationHandler {
      try await task.value
    } onCancel: {
      task.cancel()
    }
  }

  static func fromHuggingFace(_ response: HTTPURLResponse) -> Self? {
    guard (200..<400).contains(response.statusCode),
      let value = response.value(forHTTPHeaderField: "X-Linked-Etag")
        ?? response.value(forHTTPHeaderField: "ETag")
    else { return nil }
    let digest = value.trimmingCharacters(in: CharacterSet(charactersIn: "\"")).lowercased()
    if validHex(digest, length: 64) { return .sha256(digest) }
    if validHex(digest, length: 40) { return .gitBlobSHA1(digest) }
    return nil
  }
}

struct ModelFileMetadata: Sendable {
  let sizeBytes: Int64?
  let checksum: ModelFileChecksum
  var acceptsRanges = false

  static func fromHuggingFace(_ url: URL, configuration: URLSessionConfiguration = .ephemeral)
    async throws -> Self?
  {
    guard ModelFileChecksum.isHubResolveURL(url) else { return nil }
    let session = URLSession(
      configuration: configuration, delegate: ChecksumMetadataRedirectDelegate(),
      delegateQueue: nil
    )
    defer { session.invalidateAndCancel() }
    var request = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData)
    request.httpMethod = "HEAD"
    request.timeoutInterval = 30
    let (_, response) = try await normalizeCancellationError {
      try await session.data(for: request)
    }
    try Task.checkCancellation()
    guard let response = response as? HTTPURLResponse else { throw ModelAssetError.invalidResponse }
    guard (200..<400).contains(response.statusCode) else {
      throw ModelDownloadHTTPResponse.httpError(response)
    }
    return try fromHuggingFace(response)
  }

  static func fromHuggingFace(_ response: HTTPURLResponse) throws -> Self {
    guard let checksum = ModelFileChecksum.fromHuggingFace(response) else {
      throw ModelDownloadIntegrityError.missingChecksum
    }
    // A redirect's Content-Length describes its response body, not the model.
    let size =
      response.value(forHTTPHeaderField: "X-Linked-Size").flatMap(Int64.init)
      ?? ((200..<300).contains(response.statusCode)
        ? response.value(forHTTPHeaderField: "Content-Length").flatMap(Int64.init) : nil)
    return Self(
      sizeBytes: size.flatMap { $0 > 0 ? $0 : nil }, checksum: checksum,
      acceptsRanges: response.value(forHTTPHeaderField: "Accept-Ranges")?.lowercased() == "bytes")
  }
}

/// Normalizes the URL-loading system's cancellation spelling to
/// `CancellationError` at public entry points whose HEAD probes use
/// `URLSession.data(for:)` directly.
func normalizeCancellationError<T>(_ body: () async throws -> T) async throws -> T {
  do {
    return try await body()
  } catch let error as URLError where error.code == .cancelled {
    throw CancellationError()
  }
}

enum ModelDownloadHTTPResponse {
  /// Sanitized HTTP failure: status and host only. Final resolved URLs can
  /// carry signed CDN query strings and headers can carry credentials, so
  /// neither ever enters an error handed to callers.
  static func httpError(_ response: HTTPURLResponse) -> ModelAssetError {
    .httpStatus(code: response.statusCode, host: response.url?.host)
  }
}

private final class ChecksumMetadataRedirectDelegate: NSObject, URLSessionTaskDelegate, Sendable {
  func urlSession(
    _ session: URLSession, task: URLSessionTask,
    willPerformHTTPRedirection response: HTTPURLResponse, newRequest request: URLRequest,
    completionHandler: @escaping @Sendable (URLRequest?) -> Void
  ) {
    // Preserve the Hub's digest before redirecting to a CDN whose ETag may
    // describe an entirely different object. Allow Hub repository redirects.
    if ModelFileChecksum.fromHuggingFace(response) != nil {
      completionHandler(nil)
    } else {
      completionHandler(request.url.map(ModelFileChecksum.isHubURL) == true ? request : nil)
    }
  }
}
