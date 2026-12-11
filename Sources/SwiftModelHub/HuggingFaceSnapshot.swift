import Foundation

/// One resolved repository snapshot keeps every file in a transfer consistent
/// while apps continue following the publisher's latest main branch.
public struct HuggingFaceSnapshot: Sendable {
  public struct File: Sendable {
    public let path: String
    public let size: Int64
    /// LFS SHA-256 when the Hub reports one; nil for ordinary Git files,
    /// whose Git blob SHA-1 the downloader captures from Hub metadata.
    public let sha256: String?
    public let downloadURL: URL

    public init(path: String, size: Int64, sha256: String?, downloadURL: URL) {
      self.path = path
      self.size = size
      self.sha256 = sha256
      self.downloadURL = downloadURL
    }
  }
  public let revision: String
  public let files: [File]

  public init(revision: String, files: [File]) {
    self.revision = revision
    self.files = files
  }

  /// Resolves one revision's file listing. `revision` defaults to `main`
  /// (the Hub reports the concrete commit SHA in `revision` of the result);
  /// pass a branch, tag, or commit SHA to pin a transfer.
  public static func resolve(
    repository: String, revision: String = "main", prefix: String = ""
  ) async throws -> Self {
    try await resolve(
      repository: repository, revision: revision, prefix: prefix, configuration: .ephemeral)
  }

  static func resolve(
    repository: String, revision: String = "main", prefix: String,
    configuration: URLSessionConfiguration
  )
    async throws -> Self
  {
    guard safePath(revision) else {
      throw ModelAssetError.invalidRequest("Invalid revision: \(revision)")
    }
    guard safePath(repository), repository.split(separator: "/").count == 2,
      prefix.isEmpty || (prefix.hasSuffix("/") && safePath(String(prefix.dropLast())))
    else {
      throw ModelAssetError.invalidRepository(repository)
    }
    struct Response: Decodable {
      struct Item: Decodable {
        struct LFS: Decodable { let sha256: String }
        let rfilename: String
        let size: Int64?
        let lfs: LFS?
      }
      let sha: String
      let siblings: [Item]
    }
    guard let apiURL = apiURL(repository: repository, revision: revision) else {
      throw ModelAssetError.invalidRepository(repository)
    }
    let session = URLSession(configuration: configuration)
    defer { session.invalidateAndCancel() }
    var request = URLRequest(url: apiURL, cachePolicy: .reloadIgnoringLocalCacheData)
    request.timeoutInterval = 30
    let (data, response) = try await normalizeCancellationError { try await session.data(for: request) }
    guard let httpResponse = response as? HTTPURLResponse else {
      throw ModelAssetError.invalidResponse
    }
    guard httpResponse.statusCode == 200 else {
      throw ModelDownloadHTTPResponse.httpError(httpResponse)
    }
    let decoded = try JSONDecoder().decode(Response.self, from: data)
    guard ModelFileChecksum.validHex(decoded.sha, length: 40) else {
      throw ModelAssetError.invalidResponse
    }
    var seen = Set<String>()
    let files = try decoded.siblings.filter { $0.rfilename.hasPrefix(prefix) }.map { item in
      guard safePath(item.rfilename), seen.insert(item.rfilename).inserted,
        let size = item.size, size >= 0,
        let downloadURL = downloadURL(
          repository: repository, revision: decoded.sha, path: item.rfilename)
      else { throw ModelAssetError.invalidResponse }
      if let digest = item.lfs?.sha256 { _ = try ModelFileChecksum(sha256: digest) }
      return File(
        path: String(item.rfilename.dropFirst(prefix.count)), size: size,
        sha256: item.lfs?.sha256.lowercased(),
        downloadURL: downloadURL)
    }
    return Self(revision: decoded.sha, files: files)
  }

  static func apiURL(repository: String, revision: String) -> URL? {
    var url = URL(string: "https://huggingface.co")?
      .appendingPathComponent("api", isDirectory: true)
      .appendingPathComponent("models", isDirectory: true)
    for segment in repository.split(separator: "/", omittingEmptySubsequences: false) {
      url = url?.appendingPathComponent(String(segment), isDirectory: true)
    }
    url = url?.appendingPathComponent("revision", isDirectory: true)
    // Revisions may contain slashes (branch names like `feature/foo`);
    // append segment-wise so the slash stays a path separator.
    let segments = revision.split(separator: "/", omittingEmptySubsequences: false)
    for (index, segment) in segments.enumerated() {
      url = url?.appendingPathComponent(
        String(segment), isDirectory: index < segments.count - 1)
    }
    guard var components = url.flatMap({ URLComponents(url: $0, resolvingAgainstBaseURL: false) })
    else { return nil }
    components.queryItems = [URLQueryItem(name: "blobs", value: "true")]
    return components.url
  }

  /// Percent-encodes each path segment so filenames containing spaces,
  /// `#`, `?`, or non-ASCII bytes produce valid URLs instead of crashing.
  static func downloadURL(repository: String, revision: String, path: String) -> URL? {
    var url = URL(string: "https://huggingface.co")
    for segment in repository.split(separator: "/", omittingEmptySubsequences: false) {
      url = url?.appendingPathComponent(String(segment), isDirectory: true)
    }
    url = url?.appendingPathComponent("resolve", isDirectory: true)
    url = url?.appendingPathComponent(revision, isDirectory: true)
    for segment in path.split(separator: "/", omittingEmptySubsequences: false) {
      url = url?.appendingPathComponent(String(segment))
    }
    return url
  }

  private static func safePath(_ path: String) -> Bool {
    !path.isEmpty && !path.contains("\\") && !path.contains(":") && !path.contains("%")
      && !path.unicodeScalars.contains(where: { $0.properties.generalCategory == .control })
      && path.split(separator: "/", omittingEmptySubsequences: false).allSatisfy {
        !$0.isEmpty && $0 != "." && $0 != ".."
      }
  }
}
