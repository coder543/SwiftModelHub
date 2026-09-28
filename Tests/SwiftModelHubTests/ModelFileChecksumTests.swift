import CryptoKit
import Foundation
import Testing

@testable import SwiftModelHub

struct ModelFileChecksumTests {
  @Test func hubChecksumLookupFailsClosedWhenMetadataIsMissing() async throws {
    let configuration = URLSessionConfiguration.ephemeral
    configuration.protocolClasses = [ChecksumMetadataProtocol.self]
    let base = URL(string: "https://huggingface.co/test/repo/resolve/snapshot/")!
    #expect(
      try await ModelFileChecksum.fromHuggingFace(
        base.appendingPathComponent("weights"),
        configuration: configuration) == .sha256(String(repeating: "a", count: 64)))
    await #expect(throws: ModelDownloadIntegrityError.missingChecksum) {
      try await ModelFileChecksum.fromHuggingFace(
        base.appendingPathComponent("missing"), configuration: configuration)
    }
    #expect(
      try await ModelFileChecksum.fromHuggingFace(
        URL(string: "https://example.com/weights")!,
        configuration: configuration) == nil)
  }
  @Test func hubMetadataUsesLinkedDigestBeforeCDNETag() throws {
    let url = URL(string: "https://huggingface.co/test/repo/resolve/main/weights")!
    let sha = String(repeating: "a", count: 64)
    let response = try #require(
      HTTPURLResponse(
        url: url, statusCode: 302, httpVersion: nil,
        headerFields: ["X-Linked-Etag": "\"\(sha)\"", "ETag": "cdn-etag"]))
    #expect(ModelFileChecksum.fromHuggingFace(response) == .sha256(sha))
    let git = String(repeating: "b", count: 40)
    #expect(
      ModelFileChecksum.fromHuggingFace(
        try #require(
          HTTPURLResponse(
            url: url, statusCode: 200,
            httpVersion: nil, headerFields: ["ETag": "\"\(git)\""])))
        == .gitBlobSHA1(git))
    #expect(
      ModelFileChecksum.fromHuggingFace(
        try #require(
          HTTPURLResponse(
            url: url, statusCode: 200,
            httpVersion: nil, headerFields: ["ETag": "not-a-digest"]))) == nil)
  }

  @Test func gitBlobDigestIncludesHeaderAndSHA256DetectsSameSizeCorruption() throws {
    let file = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    defer { try? FileManager.default.removeItem(at: file) }
    try Data("abc".utf8).write(to: file)
    try ModelFileChecksum.gitBlobSHA1("f2ba8f84ab5c1bce84a7b441cb1959cfc7093b7f").verify(file)
    let checksum = try ModelFileChecksum(
      sha256: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
    try checksum.verify(file)
    try Data("bad".utf8).write(to: file)
    #expect(throws: ModelDownloadIntegrityError.self) { try checksum.verify(file) }
  }

}

private final class ChecksumMetadataProtocol: URLProtocol, @unchecked Sendable {
  override class func canInit(with request: URLRequest) -> Bool { true }
  override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
  override func startLoading() {
    guard request.httpMethod == "HEAD", let url = request.url else {
      client?.urlProtocol(self, didFailWithError: URLError(.badURL))
      return
    }
    let headers =
      url.lastPathComponent == "weights"
      ? ["X-Linked-Etag": String(repeating: "a", count: 64), "ETag": "cdn-object"] : [:]
    let response = HTTPURLResponse(
      url: url, statusCode: 200, httpVersion: nil, headerFields: headers)!
    client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
    client?.urlProtocolDidFinishLoading(self)
  }
  override func stopLoading() {}
}
