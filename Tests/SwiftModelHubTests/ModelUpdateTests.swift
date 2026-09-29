import CryptoKit
import Foundation
import Testing
@testable import SwiftModelHub

struct ModelUpdateTests {
    @Test func payloadChangesMatterButDocumentationAndCommitChangesDoNot() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try Data("abc".utf8).write(to: root.appendingPathComponent("weights"))
        try Data("{}".utf8).write(to: root.appendingPathComponent("metadata.json"))
        let configuration = URLSessionConfiguration.ephemeral
        configuration.protocolClasses = [ModelUpdateProtocol.self]
        let checker = HuggingFaceModelUpdates(configuration: configuration)
        let first = try await checker.check(repository: "test/current", directory: root)
        #expect(!first.isAvailable)
        let docs = try await checker.check(repository: "test/docs", directory: root)
        #expect(docs.revision != first.revision)
        #expect(!docs.isAvailable)
        let weights = try await checker.check(repository: "test/weights", directory: root)
        #expect(weights.changedFiles == ["weights"])
        let metadata = try await checker.check(repository: "test/metadata", directory: root)
        #expect(metadata.changedFiles == ["metadata.json"])
        let added = try await checker.check(repository: "test/added", directory: root)
        #expect(added.changedFiles == ["extra.weights"])
        // Returning to unchanged remote content clears availability.
        #expect(try await checker.check(repository: "test/current", directory: root).isAvailable == false)
        // A cached local identity must not mask later local replacement.
        try Data("bad".utf8).write(to: root.appendingPathComponent("weights"), options: .atomic)
        #expect(try await checker.check(repository: "test/current", directory: root).changedFiles == ["weights"])
    }

    @Test func unpublishedEvaluationDoesNotOfferPublishedWeightsAsAnUpgrade() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try Data("local-new-weights".utf8).write(to: root.appendingPathComponent("weights"))
        func digest(_ value: String) -> String { SHA256.hash(data: Data(value.utf8)).map { String(format: "%02x", $0) }.joined() }
        let marker: [String: Any] = ["repository": "test/current", "prefix": "", "upstreamRuntimeFiles": [
            "weights": "3:" + digest("abc"), "metadata.json": "2:" + digest("{}")]]
        try JSONSerialization.data(withJSONObject: marker).write(to: root.appendingPathComponent(".hf-local-evaluation.json"))
        let configuration = URLSessionConfiguration.ephemeral
        configuration.protocolClasses = [ModelUpdateProtocol.self]
        let checker = HuggingFaceModelUpdates(configuration: configuration)
        #expect(try await checker.check(repository: "test/current", directory: root).isAvailable == false)
        // A receipt cannot suppress a different repository's runtime update.
        #expect(try await checker.check(repository: "test/weights", directory: root).isAvailable)
    }

    @Test func selectionIgnoresOtherProfilesAndInvalidMetadataFailsClosed() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try Data("abc".utf8).write(to: root.appendingPathComponent("weights"))
        let configuration = URLSessionConfiguration.ephemeral
        configuration.protocolClasses = [ModelUpdateProtocol.self]
        let checker = HuggingFaceModelUpdates(configuration: configuration)
        #expect(try await checker.check(repository: "test/profiles", directory: root,
            prefix: "fast/", paths: ["weights"]).isAvailable == false)
        #expect(try await checker.check(repository: "test/current", directory: root,
            paths: ["removed.weights"]).changedFiles == ["removed.weights"])
        await #expect(throws: ModelDownloadIntegrityError.missingChecksum) {
            try await checker.check(repository: "test/invalid", directory: root)
        }
    }
}

private final class ModelUpdateProtocol: URLProtocol, @unchecked Sendable {
    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
    override func startLoading() {
        let url = request.url!
        let name = url.pathComponents[4]
        func file(_ path: String, _ value: String) -> [String: Any] {
            ["rfilename": path, "size": value.utf8.count,
             "lfs": ["sha256": SHA256.hash(data: Data(value.utf8)).map { String(format: "%02x", $0) }.joined()]]
        }
        var files: [[String: Any]] = [file("weights", name == "weights" ? "def" : "abc"),
            file("metadata.json", name == "metadata" ? "[]" : "{}"), file("README.md", "anything")]
        if name == "added" { files.append(file("extra.weights", "new")) }
        if name == "profiles" { files = [file("fast/weights", "abc"), file("quality/weights", "different")] }
        if name == "invalid" { files = [["rfilename": "weights", "size": 3]] }
        let data = try! JSONSerialization.data(withJSONObject: ["sha": String(repeating: name == "docs" ? "b" : "a", count: 40), "siblings": files])
        let response = HTTPURLResponse(url: url, statusCode: 200, httpVersion: nil, headerFields: nil)!
        client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
        client?.urlProtocol(self, didLoad: data)
        client?.urlProtocolDidFinishLoading(self)
    }
    override func stopLoading() {}
}
