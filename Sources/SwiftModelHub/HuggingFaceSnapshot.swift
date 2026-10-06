import Foundation

/// One resolved repository snapshot keeps every file in a transfer consistent
/// while apps continue following the publisher's latest main branch.
public struct HuggingFaceSnapshot: Sendable {
  public struct File: Sendable {
    public let path: String
    public let size: Int64
    public let sha256: String?
    public let downloadURL: URL
  }
  public let revision: String
  public let files: [File]

  public static func resolve(repository: String, prefix: String = "") async throws -> Self {
    try await resolve(repository: repository, prefix: prefix, configuration: .ephemeral)
  }

  static func resolve(repository: String, prefix: String, configuration: URLSessionConfiguration)
    async throws -> Self
  {
    guard safePath(repository), repository.split(separator: "/").count == 2,
      prefix.isEmpty || (prefix.hasSuffix("/") && safePath(String(prefix.dropLast())))
    else {
      throw ModelAssetError.badResponse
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
    let session = URLSession(configuration: configuration)
    defer { session.invalidateAndCancel() }
    var request = URLRequest(
      url: URL(string: "https://huggingface.co/api/models/\(repository)/revision/main?blobs=true")!)
    request.timeoutInterval = 30
    let (data, response) = try await session.data(for: request)
    guard (response as? HTTPURLResponse)?.statusCode == 200 else {
      throw ModelAssetError.badResponse
    }
    let decoded = try JSONDecoder().decode(Response.self, from: data)
    guard ModelFileChecksum.validHex(decoded.sha, length: 40) else {
      throw ModelAssetError.badResponse
    }
    var seen = Set<String>()
    let files = try decoded.siblings.filter { $0.rfilename.hasPrefix(prefix) }.map { item in
      guard safePath(item.rfilename), seen.insert(item.rfilename).inserted,
        let size = item.size, size >= 0
      else { throw ModelAssetError.badResponse }
      if let digest = item.lfs?.sha256 { _ = try ModelFileChecksum(sha256: digest) }
      return File(
        path: String(item.rfilename.dropFirst(prefix.count)), size: size,
        sha256: item.lfs?.sha256.lowercased(),
        downloadURL: URL(
          string: "https://huggingface.co/\(repository)/resolve/\(decoded.sha)/\(item.rfilename)")!)
    }
    return Self(revision: decoded.sha, files: files)
  }

  private static func safePath(_ path: String) -> Bool {
    !path.isEmpty && !path.contains("\\") && !path.contains(":") && !path.contains("%")
      && path.split(separator: "/", omittingEmptySubsequences: false).allSatisfy {
        !$0.isEmpty && $0 != "." && $0 != ".."
      }
  }
}
