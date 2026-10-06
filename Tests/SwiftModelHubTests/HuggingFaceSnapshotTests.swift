import Foundation
import Testing

@testable import SwiftModelHub

struct HuggingFaceSnapshotTests {
  @Test func transferURLsShareOneResolvedLatestRevision() async throws {
    let config = URLSessionConfiguration.ephemeral
    config.protocolClasses = [SnapshotFixture.self]
    let snapshot = try await HuggingFaceSnapshot.resolve(
      repository: "fixture/model", prefix: "watch/", configuration: config)
    #expect(snapshot.files.count == 2)
    #expect(snapshot.files.map(\.path) == ["bundle.tar", "loading.json"])
    for file in snapshot.files {
      #expect(file.downloadURL.path.contains("/resolve/" + snapshot.revision + "/watch/"))
      #expect(!file.downloadURL.path.contains("/resolve/main/"))
    }
    #expect(snapshot.files[0].sha256 == String(repeating: "a", count: 64))
  }
}
private final class SnapshotFixture: URLProtocol, @unchecked Sendable {
  override class func canInit(with request: URLRequest) -> Bool { true }
  override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
  override func startLoading() {
    #expect(request.url?.query == "blobs=true")
    let data = try! JSONSerialization.data(withJSONObject: [
      "sha": String(repeating: "b", count: 40),
      "siblings": [
        [
          "rfilename": "watch/bundle.tar", "size": 1024,
          "lfs": ["sha256": String(repeating: "a", count: 64)],
        ],
        ["rfilename": "watch/loading.json", "size": 32],
        ["rfilename": "other/weights", "size": 100],
      ],
    ])
    client?.urlProtocol(
      self,
      didReceive: HTTPURLResponse(
        url: request.url!, statusCode: 200, httpVersion: nil, headerFields: nil)!,
      cacheStoragePolicy: .notAllowed)
    client?.urlProtocol(self, didLoad: data)
    client?.urlProtocolDidFinishLoading(self)
  }
  override func stopLoading() {}
}
