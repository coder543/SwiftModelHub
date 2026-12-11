//
//  HuggingFaceModelDownloadTests.swift
//  SwiftModelHubTests
//
//  Exercises the model-download paths of HuggingFaceModelAssetManager against a
//  local HTTP server, including parallel range-chunk reassembly and fallback to
//  a single stream when a server does not honor Range requests.
//

import CryptoKit
import Foundation
import Network
import Testing

@testable import SwiftModelHub

/// Minimal HTTP server serving one fixed payload with optional Range support.
final class LocalRangeHTTPServer: @unchecked Sendable {
    let payload: Data
    /// Sent in the HEAD response; when false the manager never attempts parallel chunks.
    var advertisesRanges = true
    /// When false, GET requests answer a full 200 body even for Range requests.
    var honorsRanges = true
    var reportsNotFound = false
    var fullBodyStatus = 200
    var corruptRangeHeaders = false
    var holdsHeadResponses = false
    var onHeadRequest: (@Sendable () -> Void)?
    var holdsGetResponses = false
    var onGetRequest: (@Sendable () -> Void)?
    var etag: String?

    private let queue = DispatchQueue(label: "CompendiumTests.LocalRangeHTTPServer")
    private var listener: NWListener?
    private var connections: [NWConnection] = []
    private(set) var port: UInt16 = 0
    private var receivedRangeRequests = 0
    private var receivedGetRequests = 0
    private var receivedHeadRequests = 0
    private var receivedAuthorization = false
    private var receivedPaths: Set<String> = []
    var requestedPathCount: Int { queue.sync { receivedPaths.count } }
    var rangeRequestCount: Int { queue.sync { receivedRangeRequests } }
    var getRequestCount: Int { queue.sync { receivedGetRequests } }
    var headRequestCount: Int { queue.sync { receivedHeadRequests } }
    var sentAuthorization: Bool { queue.sync { receivedAuthorization } }

    init(payload: Data) {
        self.payload = payload
    }

    func start() throws -> URL {
        let parameters = NWParameters.tcp
        parameters.allowLocalEndpointReuse = true
        let listener = try NWListener(using: parameters, on: NWEndpoint.Port.any)
        self.listener = listener

        let ready = DispatchSemaphore(value: 0)
        listener.stateUpdateHandler = { [weak self] state in
            guard let self else { return }
            switch state {
            case .ready:
                self.port = listener.port?.rawValue ?? 0
                ready.signal()
            case .failed(let error):
                print("LocalRangeHTTPServer listener failed: \(error)")
                ready.signal()
            case .waiting(let error):
                print("LocalRangeHTTPServer listener waiting: \(error)")
            default:
                break
            }
        }
        listener.newConnectionHandler = { [weak self] connection in
            guard let self else { return }
            self.connections.append(connection)
            connection.start(queue: self.queue)
            self.receiveRequest(connection, buffer: Data())
        }
        listener.start(queue: queue)
        _ = ready.wait(timeout: .now() + 10)
        guard port != 0 else {
            throw NSError(domain: "LocalRangeHTTPServer", code: 1)
        }
        return URL(string: "http://127.0.0.1:\(port)/model.gguf")!
    }

    func stop() {
        queue.sync {
            listener?.cancel()
            for connection in connections {
                connection.cancel()
            }
        }
    }

    private func receiveRequest(_ connection: NWConnection, buffer: Data) {
        connection.receive(minimumIncompleteLength: 1, maximumLength: 64 * 1024) {
            [weak self] data, _, isComplete, error in
            guard let self else { return }
            var buffer = buffer
            if let data {
                buffer.append(data)
            }
            if let headerEnd = buffer.range(of: Data("\r\n\r\n".utf8)) {
                let head = String(
                    decoding: buffer[buffer.startIndex..<headerEnd.lowerBound], as: UTF8.self)
                self.respond(connection, head: head)
            } else if error == nil && !isComplete {
                self.receiveRequest(connection, buffer: buffer)
            } else {
                connection.cancel()
            }
        }
    }

    private func respond(_ connection: NWConnection, head: String) {
        let lines = head.split(separator: "\r\n", omittingEmptySubsequences: false)
        let method = lines.first.map { $0.split(separator: " ").first.map(String.init) ?? "" } ?? ""
        var rangeHeader: String?
        for line in lines.dropFirst() {
            let parts = line.split(separator: ":", maxSplits: 1)
            if parts.first?.lowercased() == "authorization" {
                receivedAuthorization = true
            }
            if parts.count == 2,
                parts[0].trimmingCharacters(in: .whitespaces).lowercased() == "range"
            {
                rangeHeader = parts[1].trimmingCharacters(in: .whitespaces)
            }
        }

        func send(_ body: Data, status: String, contentLength: Int, extraHeaders: String) {
            var response = "HTTP/1.1 \(status)\r\n"
            response += "Content-Length: \(contentLength)\r\n"
            response += extraHeaders
            response += "Connection: close\r\n\r\n"
            var full = Data(response.utf8)
            if method != "HEAD" {
                full.append(body)
            }
            Self.sendInChunks(connection, full, chunkSize: 256 * 1024)
        }

        if reportsNotFound {
            send(Data(), status: "404 Not Found", contentLength: 0, extraHeaders: "")
            return
        }
        if method == "HEAD" {
            receivedHeadRequests += 1
            onHeadRequest?()
            if holdsHeadResponses { return }
            let acceptRanges =
                (advertisesRanges ? "Accept-Ranges: bytes\r\n" : "")
                + (etag.map { "ETag: \"\($0)\"\r\n" } ?? "")
            send(Data(), status: "200 OK", contentLength: payload.count, extraHeaders: acceptRanges)
            return
        }

        receivedGetRequests += 1
        if let path = lines.first?.split(separator: " ").dropFirst().first {
            receivedPaths.insert(String(path))
        }
        onGetRequest?()
        if holdsGetResponses { return }
        if let rangeHeader, honorsRanges, rangeHeader.hasPrefix("bytes=") {
            receivedRangeRequests += 1
            let parts = rangeHeader.dropFirst("bytes=".count).split(separator: "-")
            if parts.count == 2, let start = Int64(parts[0]), let end = Int64(parts[1]),
                start >= 0, end >= start, start < Int64(payload.count)
            {
                let clampedEnd = min(end, Int64(payload.count) - 1)
                let slice = payload.subdata(
                    in: Range(uncheckedBounds: (Int(start), Int(clampedEnd) + 1)))
                let extra =
                    "Accept-Ranges: bytes\r\nContent-Range: bytes \(start)-\(clampedEnd)/\(payload.count + (corruptRangeHeaders ? 1 : 0))\r\n"
                send(
                    slice, status: "206 Partial Content", contentLength: slice.count,
                    extraHeaders: extra)
                return
            }
            send(Data(), status: "416 Range Not Satisfiable", contentLength: 0, extraHeaders: "")
            return
        }

        var extra = advertisesRanges ? "Accept-Ranges: bytes\r\n" : ""
        if fullBodyStatus == 206 {
            extra += "Content-Range: bytes 0-\(payload.count - 1)/\(payload.count)\r\n"
        }
        send(
            payload,
            status:
                "\(fullBodyStatus) \(HTTPURLResponse.localizedString(forStatusCode: fullBodyStatus))",
            contentLength: payload.count, extraHeaders: extra)
    }

    private static func sendInChunks(
        _ connection: NWConnection, _ data: Data, chunkSize: Int, offset: Int = 0
    ) {
        let end = min(offset + chunkSize, data.count)
        let slice = data.subdata(in: Range(uncheckedBounds: (offset, end)))
        connection.send(
            content: slice,
            completion: .contentProcessed { error in
                guard error == nil else { return }
                if end < data.count {
                    sendInChunks(connection, data, chunkSize: chunkSize, offset: end)
                } else {
                    connection.send(
                        content: nil, contentContext: .finalMessage, isComplete: true,
                        completion: .contentProcessed { _ in
                            connection.cancel()
                        })
                }
            })
    }
}

@Suite(.serialized)
@MainActor
struct HuggingFaceModelDownloadTests {
    @Test(arguments: [false, true])
    func splitGGUFRequiresAndManagesSiblingShards(shared: Bool) async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let payload = Data([8, 6, 7, 5])
        let server = LocalRangeHTTPServer(payload: payload)
        let checksum = SHA256.hash(data: payload).map { String(format: "%02x", $0) }.joined()
        let source = try server.start().deletingLastPathComponent()
        defer { server.stop() }
        let primaryName = "model-00001-of-00002.gguf"
        let shardName = "model-00002-of-00002.gguf"
        let primary = source.appendingPathComponent(primaryName)
        let shard = source.appendingPathComponent(shardName)
        let storage = SharedModelStorage(
            containerURL: root.appendingPathComponent("group"), clientIdentifier: "app")
        let manager = HuggingFaceModelAssetManager(
            applicationSupportDirectory: root.appendingPathComponent("private"),
            sharedStorage: shared ? storage : nil,
            metadataResolver: { _ in
                ModelFileMetadata(sizeBytes: Int64(payload.count), checksum: .sha256(checksum))
            })
        let mainOnly = ModelAsset(
            id: "model", displayName: "Model", quantization: "Test", fileName: primaryName,
            downloadURL: primary)
        let bundle = ModelAsset(
            id: "model", displayName: "Model", quantization: "Test", fileName: primaryName,
            downloadURL: primary,
            additionalShards: [
                .init(downloadURL: shard)
            ])

        try await manager.downloadLanguageModel(mainOnly) { _ in }
        let target = await manager.localModelURL(for: bundle)
        #expect(await manager.status(for: bundle).state == .incomplete(target))
        var progress: ModelDownloadProgress?
        try await manager.downloadLanguageModel(bundle) { progress = $0 }
        #expect(await manager.status(for: bundle).state == .complete(target))
        let sibling = target.deletingLastPathComponent().appendingPathComponent(shardName)
        #expect(try Data(contentsOf: sibling) == payload)
        #expect(progress == ModelDownloadProgress(bytesWritten: 8, totalBytes: 8))
        #expect(await manager.discoveredLocalModels(excluding: [bundle]).isEmpty)

        try await manager.deleteLanguageModel(bundle)
        #expect(await manager.status(for: bundle).state == .missing)
        #expect(!FileManager.default.fileExists(atPath: sibling.path))
    }

    @Test(arguments: [false, true])
    func verifiedModelsAndCompanionsReportComplete(shared: Bool) async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let payload = Data([1, 2, 3, 4, 5])
        let server = LocalRangeHTTPServer(payload: payload)
        server.etag = SHA256.hash(data: payload).map { String(format: "%02x", $0) }.joined()
        let source = try server.start()
        defer { server.stop() }
        let storage = SharedModelStorage(
            containerURL: root.appendingPathComponent("group"), clientIdentifier: "app")
        let manager = HuggingFaceModelAssetManager(
            applicationSupportDirectory: root.appendingPathComponent("private"),
            sharedStorage: shared ? storage : nil,
            metadataResolver: { url in
                var request = URLRequest(url: url)
                request.httpMethod = "HEAD"
                let (_, response) = try await URLSession.shared.data(for: request)
                return try ModelFileMetadata.fromHuggingFace(response as! HTTPURLResponse)
            })
        let model = ModelAsset(
            id: "stale", displayName: "Stale estimates", quantization: "Test",
            fileName: "model.gguf", downloadURL: source, projectorIsRequired: true,
            speculativeDrafter: .init(
                type: .mtp, fileName: "draft.gguf",
                downloadURL: source.deletingLastPathComponent().appendingPathComponent(
                    "draft.gguf")),
            multimodalProjector: .init(
                repositoryID: "test/repo", fileName: "mmproj.gguf",
                downloadURL: source.deletingLastPathComponent().appendingPathComponent(
                    "mmproj.gguf")))
        var updates: [ModelDownloadProgress] = []
        try await manager.downloadLanguageModel(model) { updates.append($0) }
        let status = await manager.status(for: model)
        #expect(status.isComplete)
        #expect(status.multimodalProjectorURL != nil)
        #expect(status.speculativeDrafterURL != nil)
        #expect(server.getRequestCount == 3)
        #expect(
            server.headRequestCount == 3,
            "Checksum, progress, and range metadata must share one request per file")
        #expect(updates.last == ModelDownloadProgress(bytesWritten: 15, totalBytes: 15))
        let reopened = HuggingFaceModelAssetManager(
            applicationSupportDirectory: root.appendingPathComponent("private"),
            sharedStorage: shared ? storage : nil,
            metadataResolver: { _ in throw URLError(.notConnectedToInternet) })
        #expect(await reopened.status(for: model).isComplete)
        #expect(server.headRequestCount == 3)
    }

    @Test func reportedSizeNeverOverridesAValidChecksum() async throws {
        let payload = Data([1, 2, 3, 4, 5])
        let server = LocalRangeHTTPServer(payload: payload)
        let source = try server.start()
        defer { server.stop() }
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let manager = HuggingFaceModelAssetManager(
            applicationSupportDirectory: root,
            metadataResolver: { _ in
                ModelFileMetadata(
                    sizeBytes: 999,
                    checksum: .sha256(
                        SHA256.hash(data: payload).map { String(format: "%02x", $0) }.joined()))
            })
        let target = root.appendingPathComponent("weights.gguf")
        try await manager.downloadFile(from: source, to: target) { _ in }
        #expect(try Data(contentsOf: target) == payload)
    }

    @Test(arguments: ["missing", "invalid"])
    func missingOrInvalidHubChecksumRejectsBeforeTransferringPayload(kind: String) async throws {
        let server = LocalRangeHTTPServer(payload: Data([1, 2, 3, 4]))
        server.etag = kind == "invalid" ? "not-a-checksum" : nil
        let source = try server.start()
        defer { server.stop() }
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let manager = HuggingFaceModelAssetManager(
            applicationSupportDirectory: root,
            metadataResolver: { url in
                var request = URLRequest(url: url)
                request.httpMethod = "HEAD"
                let (_, response) = try await URLSession.shared.data(for: request)
                return try ModelFileMetadata.fromHuggingFace(response as! HTTPURLResponse)
            })
        let target = root.appendingPathComponent("weights.gguf")
        await #expect(throws: ModelDownloadIntegrityError.missingChecksum) {
            try await manager.downloadFile(from: source, to: target) { _ in }
        }
        #expect(server.getRequestCount == 0)
        #expect(!FileManager.default.fileExists(atPath: target.path))
    }

    @Test(arguments: [false, true])
    func missingDrafterReportsIncompleteWithoutRedownloadingTarget(shared: Bool) async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let payload = Data([1, 2, 3, 4])
        let server = LocalRangeHTTPServer(payload: payload)
        let source = try server.start()
        defer { server.stop() }
        let storage = SharedModelStorage(
            containerURL: root.appendingPathComponent("group"), clientIdentifier: "app")
        let manager = HuggingFaceModelAssetManager(
            applicationSupportDirectory: root.appendingPathComponent("private"),
            sharedStorage: shared ? storage : nil)
        let model = ModelAsset(
            id: "missing-drafter", displayName: "Model", quantization: "Q4", fileName: "model.gguf",
            downloadURL: source,
            speculativeDrafter: .init(
                type: .mtp, fileName: "drafter.gguf",
                downloadURL: source.deletingLastPathComponent().appendingPathComponent(
                    "drafter.gguf")))
        let target = await manager.localModelURL(for: model)
        if shared {
            try await storage.download(
                source: source, legacyURL: root.appendingPathComponent("missing"), target: target,
                checksum: nil
            ) { try payload.write(to: $0) }
        } else {
            try FileManager.default.createDirectory(
                at: target.deletingLastPathComponent(), withIntermediateDirectories: true)
            try payload.write(to: target)
        }
        let before = await manager.status(for: model)
        #expect(before.state == .incomplete(target))
        #expect(!before.isComplete)
        #expect(try Data(contentsOf: target) == payload)
        try await manager.downloadLanguageModel(model, verification: .allowUnverified) { _ in }
        #expect(await manager.status(for: model).isComplete)
        #expect(server.getRequestCount == 1)
        #expect(server.requestedPathCount == 1)
        #expect(try Data(contentsOf: target) == payload)
    }

    @Test(arguments: ["single", "parallel", "fallback"])
    func checksumRejectsCorruptTransfersAndRepairsSameSizeReuse(transport: String) async throws {
        let payload = Data(repeating: 19, count: 768 * 1024)
        let digest = SHA256.hash(data: payload).map { String(format: "%02x", $0) }.joined()
        let server = LocalRangeHTTPServer(payload: payload)
        server.advertisesRanges = transport != "single"
        server.honorsRanges = transport != "fallback"
        let url = try server.start()
        defer { server.stop() }
        let (_, root) = Self.makeManager()
        let manager = HuggingFaceModelAssetManager(
            applicationSupportDirectory: root,
            checksumResolver: { _ in .sha256(digest) })
        let rejectingManager = HuggingFaceModelAssetManager(
            applicationSupportDirectory: root,
            checksumResolver: { _ in .sha256(String(repeating: "0", count: 64)) })
        defer { try? FileManager.default.removeItem(at: root) }
        let oldMinimum = HuggingFaceModelAssetManager.parallelDownloadMinimumBytes
        let oldCount = HuggingFaceModelAssetManager.parallelDownloadChunkCount
        HuggingFaceModelAssetManager.parallelDownloadMinimumBytes = 512 * 1024
        HuggingFaceModelAssetManager.parallelDownloadChunkCount = 3
        defer {
            HuggingFaceModelAssetManager.parallelDownloadMinimumBytes = oldMinimum
            HuggingFaceModelAssetManager.parallelDownloadChunkCount = oldCount
        }
        let target = root.appendingPathComponent("weights.bin")
        let old = Data(repeating: 42, count: payload.count)
        try old.write(to: target)
        await #expect(throws: ModelDownloadIntegrityError.self) {
            try await rejectingManager.downloadFile(
                from: url, to: target
            ) { _ in }
        }
        #expect(try Data(contentsOf: target) == old)
        #expect(try FileManager.default.contentsOfDirectory(atPath: root.path) == ["weights.bin"])
        try await manager.downloadFile(
            from: url, to: target
        ) { _ in }
        #expect(try Data(contentsOf: target) == payload)
        let requests = server.getRequestCount
        try await manager.downloadFile(
            from: url, to: target
        ) { _ in }
        #expect(server.getRequestCount == requests)
        #expect(transport != "parallel" || server.rangeRequestCount >= 3)
    }

    @Test(arguments: ["model.gguf", "drafter.gguf", "mmproj.gguf"])
    func catalogDownloadRejectsIncorrectComponentDigest(component: String) async throws {
        let payload = Data([1, 2, 3, 4])
        let server = LocalRangeHTTPServer(payload: payload)
        let url = try server.start()
        defer { server.stop() }
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let manager = HuggingFaceModelAssetManager(
            catalog: [], applicationSupportDirectory: root, sharedStorage: nil,
            checksumResolver: { source in
                .sha256(
                    source.lastPathComponent == component
                        ? String(repeating: "0", count: 64)
                        : SHA256.hash(data: payload).map { String(format: "%02x", $0) }.joined())
            })
        let asset = ModelAsset(
            id: "components", displayName: "Components", quantization: "Test",
            fileName: "model.gguf", downloadURL: url, projectorIsRequired: true,
            speculativeDrafter: .init(
                type: .mtp, fileName: "drafter.gguf",
                downloadURL: url.deletingLastPathComponent().appendingPathComponent("drafter.gguf")),
            multimodalProjector: .init(
                repositoryID: "test/repo", fileName: "mmproj.gguf",
                downloadURL: url.deletingLastPathComponent().appendingPathComponent("mmproj.gguf")))
        await #expect(throws: ModelDownloadIntegrityError.self) {
            try await manager.downloadLanguageModel(asset, verification: .allowUnverified) { _ in }
        }
        let rejected: URL
        switch component {
        case "drafter.gguf":
            rejected = await manager.localSpeculativeDrafterURL(for: asset.speculativeDrafter!)
        case "mmproj.gguf":
            rejected = await manager.localMultimodalProjectorURL(for: asset.multimodalProjector!)
        default: rejected = await manager.localModelURL(for: asset)
        }
        #expect(!FileManager.default.fileExists(atPath: rejected.path))
    }

    @Test func requiredProjectorMissingOnServerCannotReportSuccessfulDownload() async throws {
        let server = LocalRangeHTTPServer(payload: Data([1, 2, 3, 4]))
        server.reportsNotFound = true
        let url = try server.start()
        defer { server.stop() }
        let (manager, root) = Self.makeManager()
        defer { try? FileManager.default.removeItem(at: root) }
        let asset = ModelAsset(
            id: "audio", displayName: "Audio", quantization: "Test",
            fileName: "model.gguf", downloadURL: url, projectorIsRequired: true,
            multimodalProjector: .init(
                repositoryID: "test/audio", fileName: "mmproj.gguf",
                downloadURL: url.deletingLastPathComponent().appendingPathComponent("mmproj.gguf")))
        let target = await manager.localModelURL(for: asset)
        try FileManager.default.createDirectory(
            at: target.deletingLastPathComponent(), withIntermediateDirectories: true)
        try server.payload.write(to: target)
        await #expect(throws: ModelAssetError.self) {
            try await manager.downloadLanguageModel(asset, verification: .allowUnverified) { _ in }
        }
        #expect(try Data(contentsOf: target) == server.payload)
    }
    @Test(arguments: [false, true], ["model", "drafter", "projector"])
    func changedHubChecksumReplacesOnlyTheChangedAsset(shared: Bool, component: String)
        async throws
    {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let payload = Data([5, 4, 3, 2, 1])
        let oldBytes = Data([1, 2, 3, 4])
        let server = LocalRangeHTTPServer(payload: payload)
        let source = try server.start()
        defer { server.stop() }
        let storage = SharedModelStorage(
            containerURL: root.appendingPathComponent("group"), clientIdentifier: "app")
        let manager = HuggingFaceModelAssetManager(
            applicationSupportDirectory: root.appendingPathComponent("private"),
            sharedStorage: shared ? storage : nil,
            metadataResolver: { source in
                let changedName = component == "projector" ? "mmproj" : component
                let bytes =
                    source.deletingPathExtension().lastPathComponent == changedName
                    ? payload : oldBytes
                return ModelFileMetadata(
                    sizeBytes: Int64(bytes.count),
                    checksum: .sha256(
                        SHA256.hash(data: bytes).map { String(format: "%02x", $0) }.joined()))
            })
        let drafterSource = source.deletingLastPathComponent().appendingPathComponent(
            "drafter.gguf")
        let projector = LanguageModelProjectorAsset(
            repositoryID: "test/repo", fileName: "mmproj.gguf",
            downloadURL: source.deletingLastPathComponent().appendingPathComponent("mmproj.gguf"))
        func model() -> ModelAsset {
            ModelAsset(
                id: "size-change", displayName: "Model", quantization: "Q4", fileName: "model.gguf",
                downloadURL: source, projectorIsRequired: true,
                speculativeDrafter: .init(
                    type: .mtp, fileName: "drafter.gguf", downloadURL: drafterSource),
                multimodalProjector: projector)
        }
        let original = model()
        let targets = [
            "model": await manager.localModelURL(for: original),
            "drafter": await manager.localSpeculativeDrafterURL(for: original.speculativeDrafter!),
            "projector": await manager.localMultimodalProjectorURL(for: projector),
        ]
        let sources = [
            "model": source, "drafter": drafterSource, "projector": projector.downloadURL,
        ]
        for (name, target) in targets {
            if shared {
                try await storage.download(
                    source: sources[name]!,
                    legacyURL: root.appendingPathComponent("missing/\(name)"),
                    target: target,
                    checksum: nil
                ) { try oldBytes.write(to: $0) }
            } else {
                try FileManager.default.createDirectory(
                    at: target.deletingLastPathComponent(), withIntermediateDirectories: true)
                try oldBytes.write(to: target)
            }
        }
        #expect(await manager.status(for: original).isComplete)
        let updated = model()
        let status = await manager.status(for: updated)
        // Presence alone never invalidates a previously published file; the
        // changed Hub digest is what drives replacement below.
        #expect(status.isComplete)
        #expect(status.multimodalProjectorURL != nil)
        try await manager.downloadLanguageModel(updated) { _ in }
        let repaired = await manager.status(for: updated)
        #expect(repaired.isComplete)
        #expect(repaired.multimodalProjectorURL != nil)
        #expect(repaired.speculativeDrafterURL != nil)
        for (name, target) in targets {
            #expect(try Data(contentsOf: target) == (name == component ? payload : oldBytes))
        }
        #expect(server.getRequestCount == 1)
        try await manager.downloadLanguageModel(updated) { _ in }
        #expect(server.getRequestCount == 1)
    }

    @Test(arguments: [false, true])
    func failedChecksumReplacementPreservesPreviousBytes(shared: Bool) async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let server = LocalRangeHTTPServer(payload: Data([5, 4, 3, 2, 1]))
        let source = try server.start()
        defer { server.stop() }
        let storage = SharedModelStorage(
            containerURL: root.appendingPathComponent("group"), clientIdentifier: "app")
        let manager = HuggingFaceModelAssetManager(
            applicationSupportDirectory: root.appendingPathComponent("private"),
            sharedStorage: shared ? storage : nil,
            checksumResolver: { _ in .sha256(String(repeating: "0", count: 64)) })
        let model = Self.makeAsset(url: source, byteCount: 6)
        let target = await manager.localModelURL(for: model)
        let oldBytes = Data([1, 2, 3, 4])
        if shared {
            try await storage.download(
                source: source, legacyURL: root.appendingPathComponent("missing"), target: target,
                checksum: nil
            ) { try oldBytes.write(to: $0) }
        } else {
            try FileManager.default.createDirectory(
                at: target.deletingLastPathComponent(), withIntermediateDirectories: true)
            try oldBytes.write(to: target)
        }
        await #expect(throws: ModelDownloadIntegrityError.self) {
            try await manager.downloadLanguageModel(model, verification: .allowUnverified) { _ in }
        }
        #expect(try Data(contentsOf: target) == oldBytes)
        #expect(await manager.status(for: model).isComplete)
    }

    @Test(.timeLimit(.minutes(1)))
    func filesShareTenTransferSlotsAndCancellationReturnsThem() async throws {
        let payload = Data(repeating: 42, count: 128 * 1024)
        let server = LocalRangeHTTPServer(payload: payload)
        server.holdsGetResponses = true
        let (requests, signal) = AsyncStream<Void>.makeStream()
        server.onGetRequest = { signal.yield(()) }
        let url = try server.start()
        defer {
            server.stop()
            signal.finish()
        }
        let (manager, root) = Self.makeManager()
        defer { try? FileManager.default.removeItem(at: root) }
        let originalMinimum = HuggingFaceModelAssetManager.parallelDownloadMinimumBytes
        HuggingFaceModelAssetManager.parallelDownloadMinimumBytes = Int64(payload.count)
        defer { HuggingFaceModelAssetManager.parallelDownloadMinimumBytes = originalMinimum }
        // Each file gets two ranges. Ten slots must be filled across multiple files,
        // with the remaining ranges waiting instead of starting extra connections.
        let downloads = (0..<6).map { index in
            Task {
                try await manager.downloadFile(
                    from: url.deletingLastPathComponent().appendingPathComponent("\(index).bin"),
                    to: root.appendingPathComponent("encoder/\(index).bin"),
                    verification: .allowUnverified
                ) { _ in }
            }
        }
        var count = 0
        for await _ in requests {
            count += 1
            if count == 10 { break }
        }
        try await Task.sleep(for: .milliseconds(100))
        #expect(server.getRequestCount == 10)
        #expect(server.requestedPathCount >= 5)
        downloads.forEach { $0.cancel() }
        for task in downloads {
            do {
                try await task.value
                Issue.record("Expected cancellation")
            } catch {}
        }
        let next = LocalRangeHTTPServer(payload: payload)
        let nextURL = try next.start()
        defer { next.stop() }
        let target = root.appendingPathComponent("next/weights.bin")
        try await manager.downloadFile(
            from: nextURL, to: target, verification: .allowUnverified
        ) { _ in }
        #expect(try Data(contentsOf: target) == payload)
        #expect(next.rangeRequestCount == 2)
    }

    @Test func genericDownloadValidatesBeforeReplacingAndReusesCompletedFiles() async throws {
        let payload = Data(repeating: 19, count: 4096)
        let server = LocalRangeHTTPServer(payload: payload)
        let url = try server.start()
        defer { server.stop() }
        let (_, root) = Self.makeManager()
        let digest = SHA256.hash(data: payload).map { String(format: "%02x", $0) }.joined()
        let manager = HuggingFaceModelAssetManager(
            applicationSupportDirectory: root,
            checksumResolver: { _ in .sha256(digest) })
        let rejectingManager = HuggingFaceModelAssetManager(
            applicationSupportDirectory: root,
            checksumResolver: { _ in .sha256(String(repeating: "0", count: 64)) })
        defer { try? FileManager.default.removeItem(at: root) }
        let target = root.appendingPathComponent("tokenizer.json")
        let previous = Data("old asset".utf8)
        try previous.write(to: target)
        do {
            try await rejectingManager.downloadFile(
                from: url, to: target
            ) { _ in }
            Issue.record("Expected checksum validation failure")
        } catch is ModelDownloadIntegrityError {}
        #expect(try Data(contentsOf: target) == previous)
        try await manager.downloadFile(
            from: url, to: target
        ) { _ in }
        #expect(try Data(contentsOf: target) == payload)
        let requests = server.getRequestCount
        try await manager.downloadFile(
            from: url, to: target
        ) { _ in }
        #expect(server.getRequestCount == requests)
        #expect(
            try FileManager.default.contentsOfDirectory(atPath: root.path) == ["tokenizer.json"])
    }

    private static func makePayload(_ byteCount: Int) -> Data {
        var generator = SystemRandomNumberGenerator()
        var payload = Data(capacity: byteCount)
        while payload.count < byteCount {
            var value = UInt32.random(in: 0...UInt32.max, using: &generator)
            withUnsafeBytes(of: &value) { payload.append(contentsOf: $0) }
        }
        return payload.prefix(byteCount)
    }

    private static func makeManager() -> (HuggingFaceModelAssetManager, URL) {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("CompendiumTests-\(UUID().uuidString)", isDirectory: true)
        try? FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        return (HuggingFaceModelAssetManager(catalog: [], applicationSupportDirectory: root), root)
    }

    private static func makeAsset(url: URL, byteCount: Int) -> ModelAsset {
        ModelAsset(
            id: "download_test_model",
            displayName: "Download Test",
            quantization: "Q4_K_M",
            fileName: "download-test.gguf",
            downloadURL: url,
            detail: "",
            isCustom: true
        )
    }

    @Test func parallelChunkedDownloadReassemblesFileCorrectly() async throws {
        let payload = Self.makePayload(1024 * 1024)
        let server = LocalRangeHTTPServer(payload: payload)
        let url = try server.start()
        defer { server.stop() }

        let (manager, root) = Self.makeManager()
        let originalMinimum = HuggingFaceModelAssetManager.parallelDownloadMinimumBytes
        let originalChunkCount = HuggingFaceModelAssetManager.parallelDownloadChunkCount
        HuggingFaceModelAssetManager.parallelDownloadMinimumBytes = 512 * 1024
        HuggingFaceModelAssetManager.parallelDownloadChunkCount = 3
        defer {
            HuggingFaceModelAssetManager.parallelDownloadMinimumBytes = originalMinimum
            HuggingFaceModelAssetManager.parallelDownloadChunkCount = originalChunkCount
        }

        let asset = Self.makeAsset(url: url, byteCount: payload.count)
        try await manager.downloadLanguageModel(asset, verification: .allowUnverified) { _ in }

        #expect(server.rangeRequestCount >= 2)
        #expect(!server.sentAuthorization)
        let downloaded = try Data(
            contentsOf: root.appendingPathComponent("Models").appendingPathComponent(
                "download-test.gguf")
        )
        #expect(downloaded == payload)
    }

    @Test func downloadFallsBackToSingleStreamWhenServerIgnoresRanges() async throws {
        let payload = Self.makePayload(768 * 1024)
        let server = LocalRangeHTTPServer(payload: payload)
        server.honorsRanges = false
        let url = try server.start()
        defer { server.stop() }

        let (manager, root) = Self.makeManager()
        let originalMinimum = HuggingFaceModelAssetManager.parallelDownloadMinimumBytes
        let originalChunkCount = HuggingFaceModelAssetManager.parallelDownloadChunkCount
        HuggingFaceModelAssetManager.parallelDownloadMinimumBytes = 512 * 1024
        HuggingFaceModelAssetManager.parallelDownloadChunkCount = 3
        defer {
            HuggingFaceModelAssetManager.parallelDownloadMinimumBytes = originalMinimum
            HuggingFaceModelAssetManager.parallelDownloadChunkCount = originalChunkCount
        }

        let asset = Self.makeAsset(url: url, byteCount: payload.count)
        try await manager.downloadLanguageModel(asset, verification: .allowUnverified) { _ in }

        let downloaded = try Data(
            contentsOf: root.appendingPathComponent("Models").appendingPathComponent(
                "download-test.gguf")
        )
        #expect(downloaded == payload)
    }

    @Test func smallFileDownloadsViaSingleStream() async throws {
        let payload = Self.makePayload(256 * 1024)
        let server = LocalRangeHTTPServer(payload: payload)
        let url = try server.start()
        defer { server.stop() }

        let (manager, root) = Self.makeManager()
        let originalMinimum = HuggingFaceModelAssetManager.parallelDownloadMinimumBytes
        HuggingFaceModelAssetManager.parallelDownloadMinimumBytes = 512 * 1024
        defer {
            HuggingFaceModelAssetManager.parallelDownloadMinimumBytes = originalMinimum
        }

        let asset = Self.makeAsset(url: url, byteCount: payload.count)
        try await manager.downloadLanguageModel(asset, verification: .allowUnverified) { _ in }

        let downloaded = try Data(
            contentsOf: root.appendingPathComponent("Models").appendingPathComponent(
                "download-test.gguf")
        )
        #expect(downloaded == payload)
    }

    @Test(arguments: [true, false])
    func cancellationDuringHeadProbeNeverStartsDownload(advertisesRanges: Bool) async throws {
        let server = LocalRangeHTTPServer(payload: Data(repeating: 7, count: 1024))
        server.advertisesRanges = advertisesRanges
        server.holdsHeadResponses = true
        let (heads, signalHead) = AsyncStream<Void>.makeStream()
        server.onHeadRequest = { signalHead.yield(()) }
        let url = try server.start()
        defer {
            server.stop()
            signalHead.finish()
        }
        let (manager, root) = Self.makeManager()
        defer { try? FileManager.default.removeItem(at: root) }
        let asset = Self.makeAsset(url: url, byteCount: server.payload.count)
        let download = Task { try await manager.downloadLanguageModel(asset, verification: .allowUnverified) { _ in } }
        for await _ in heads { break }
        await manager.cancelLanguageModelDownload(asset)
        do {
            try await download.value
            Issue.record("Expected cancellation during HEAD")
        } catch is CancellationError {
        }
        #expect(server.getRequestCount == 0)
        #expect(!server.sentAuthorization)
        let target = await manager.localModelURL(for: asset)
        #expect(!FileManager.default.fileExists(atPath: target.path))
    }

    @Test func rangeWriteFailureIsReportedAsAnError() async throws {
        let server = LocalRangeHTTPServer(payload: Data(repeating: 7, count: 1024))
        let url = try server.start()
        defer { server.stop() }
        let path = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try Data().write(to: path)
        defer { try? FileManager.default.removeItem(at: path) }
        // A read-only descriptor forces the same throwing write path as a disk
        // error without requiring the test machine to run out of space.
        let handle = try FileHandle(forReadingFrom: path)
        defer { try? handle.close() }
        let delegate = ChunkDownloadDelegate(
            fileHandle: handle, expectedOffset: 0, expectedLength: 1024, expectedTotalBytes: 1024
        ) { _ in }
        let session = URLSession(configuration: .ephemeral, delegate: delegate, delegateQueue: nil)
        defer { session.invalidateAndCancel() }
        var request = URLRequest(url: url)
        request.setValue("bytes=0-1023", forHTTPHeaderField: "Range")
        do {
            _ = try await delegate.run(request, in: session)
            Issue.record("Expected file-write failure")
        } catch {
            #expect((error as NSError).domain == NSCocoaErrorDomain)
        }
        #expect(try Data(contentsOf: path).isEmpty)
    }

    @Test(arguments: [true, false])
    func cancellingTheCallerCancelsActiveDownloads(advertisesRanges: Bool) async throws {
        let server = LocalRangeHTTPServer(payload: Data(repeating: 7, count: 1024))
        server.advertisesRanges = advertisesRanges
        server.holdsGetResponses = true
        let (gets, signalGet) = AsyncStream<Void>.makeStream()
        server.onGetRequest = { signalGet.yield(()) }
        let url = try server.start()
        defer {
            server.stop()
            signalGet.finish()
        }
        let (manager, root) = Self.makeManager()
        defer { try? FileManager.default.removeItem(at: root) }
        let originalMinimum = HuggingFaceModelAssetManager.parallelDownloadMinimumBytes
        HuggingFaceModelAssetManager.parallelDownloadMinimumBytes = 1
        defer { HuggingFaceModelAssetManager.parallelDownloadMinimumBytes = originalMinimum }
        let asset = Self.makeAsset(url: url, byteCount: server.payload.count)
        let download = Task { try await manager.downloadLanguageModel(asset, verification: .allowUnverified) { _ in } }
        for await _ in gets { break }
        download.cancel()
        do {
            try await download.value
            Issue.record("Expected cancellation of active downloads")
        } catch is CancellationError {
        }
        let target = await manager.localModelURL(for: asset)
        #expect(!FileManager.default.fileExists(atPath: target.path))
    }

    @Test func rangeCancellationWaitsForTheActiveDelegateCallback() async throws {
        let server = LocalRangeHTTPServer(payload: Data(repeating: 7, count: 1024 * 1024))
        let url = try server.start()
        defer { server.stop() }
        let path = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try Data().write(to: path)
        defer { try? FileManager.default.removeItem(at: path) }
        let handle = try FileHandle(forWritingTo: path)
        defer { try? handle.close() }
        let releaseCallback = DispatchSemaphore(value: 0)
        let (writes, signalWrite) = AsyncStream<Void>.makeStream()
        defer {
            releaseCallback.signal()
            signalWrite.finish()
        }
        let delegate = ChunkDownloadDelegate(
            fileHandle: handle, expectedOffset: 0,
            expectedLength: Int64(server.payload.count),
            expectedTotalBytes: Int64(server.payload.count)
        ) { _ in
            signalWrite.yield(())
            _ = releaseCallback.wait(timeout: .now() + 10)
        }
        let session = URLSession(configuration: .ephemeral, delegate: delegate, delegateQueue: nil)
        defer { session.invalidateAndCancel() }
        var request = URLRequest(url: url)
        request.setValue("bytes=0-\(server.payload.count - 1)", forHTTPHeaderField: "Range")
        var completed = false
        let download = Task {
            defer { completed = true }
            return try await delegate.run(request, in: session)
        }
        for await _ in writes { break }
        download.cancel()
        // Allow the awaiting task to resume if cancellation incorrectly finishes
        // before the still-blocked delegate callback drains.
        try await Task.sleep(for: .milliseconds(50))
        #expect(!completed)
        releaseCallback.signal()
        do {
            _ = try await download.value
            Issue.record("Expected range cancellation")
        } catch is CancellationError {
        }
        #expect(completed)
    }

    @Test func completeStatusIsPresenceUntilVerified() async throws {
        let payload = Data([9, 8, 7, 6, 5])
        let server = LocalRangeHTTPServer(payload: payload)
        let url = try server.start()
        defer { server.stop() }
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let digest = SHA256.hash(data: payload).map { String(format: "%02x", $0) }.joined()
        let manager = HuggingFaceModelAssetManager(
            applicationSupportDirectory: root,
            checksumResolver: { _ in .sha256(digest) })
        let asset = Self.makeAsset(url: url, byteCount: payload.count)
        try await manager.downloadLanguageModel(asset, verification: .allowUnverified) { _ in }
        let target = manager.localModelURL(for: asset)
        // Same-size corruption: presence still reports complete, integrity
        // verification is what catches it, and redownload repairs it.
        try Data([1, 2, 3, 4, 5]).write(to: target)
        #expect(await manager.status(for: asset).state == .complete(target))
        #expect(await manager.status(for: asset).isComplete)
        await #expect(throws: ModelDownloadIntegrityError.self) {
            _ = try await manager.verify(asset)
        }
        try await manager.downloadLanguageModel(asset, verification: .allowUnverified) { _ in }
        #expect(try Data(contentsOf: target) == payload)
        _ = try await manager.verify(asset)
    }

    @Test func nonHubDownloadFileRequiresExplicitUnverifiedPolicy() async throws {
        let payload = Data([3, 1, 4, 1, 5])
        let server = LocalRangeHTTPServer(payload: payload)
        let url = try server.start()
        defer { server.stop() }
        let (manager, root) = Self.makeManager()
        defer { try? FileManager.default.removeItem(at: root) }
        let target = root.appendingPathComponent("weights.bin")
        await #expect(throws: ModelAssetError.verificationRequired("127.0.0.1")) {
            try await manager.downloadFile(from: url, to: target) { _ in }
        }
        #expect(!FileManager.default.fileExists(atPath: target.path))
        try await manager.downloadFile(
            from: url, to: target, verification: .allowUnverified) { _ in }
        #expect(try Data(contentsOf: target) == payload)
    }

    @Test func snapshotURLsPercentEncodeFileNames() throws {
        let url = try #require(
            HuggingFaceSnapshot.downloadURL(
                repository: "owner/repo", revision: "abc123", path: "my file #1.gguf"))
        #expect(url.absoluteString == "https://huggingface.co/owner/repo/resolve/abc123/my%20file%20%231.gguf")
        let api = try #require(HuggingFaceSnapshot.apiURL(repository: "owner/repo", revision: "main"))
        #expect(api.host == "huggingface.co")
        #expect(api.absoluteString.contains("blobs=true"))
        let slashAPI = try #require(
            HuggingFaceSnapshot.apiURL(repository: "owner/repo", revision: "feature/foo"))
        #expect(slashAPI.absoluteString.contains("/revision/feature/foo"))
        #expect(!slashAPI.absoluteString.contains("%2F"))
    }

    @Test func httpErrorsAreSanitizedToStatusAndHost() throws {
        let response = try #require(
            HTTPURLResponse(
                url: URL(string: "https://huggingface.co/o/r/resolve/main/m.gguf?sig=SECRET")!,
                statusCode: 404, httpVersion: nil,
                headerFields: ["Set-Cookie": "session=SECRET"]))
        let error = ModelDownloadHTTPResponse.httpError(response)
        #expect(error == .httpStatus(code: 404, host: "huggingface.co"))
        #expect(!error.localizedDescription.contains("SECRET"))
    }

    @Test(arguments: [false, true])
    func hubBlobURLCatalogModelFailsClosedWithoutChecksum(allowUnverified: Bool) async throws {
        // A Hub-host URL that is not a /resolve/ URL has no digest source;
        // it must fail closed under BOTH policies, never publish HTML
        // error bytes as a model.
        let (manager, root) = Self.makeManager()
        defer { try? FileManager.default.removeItem(at: root) }
        let asset = ModelAsset(
            id: "blob", displayName: "Blob", quantization: "Test", fileName: "model.gguf",
            downloadURL: URL(string: "https://huggingface.co/o/r/blob/main/model.gguf")!)
        await #expect(throws: ModelDownloadIntegrityError.missingChecksum) {
            try await manager.downloadLanguageModel(
                asset, verification: allowUnverified ? .allowUnverified : .hubMetadataRequired
            ) { _ in }
        }
        let target = manager.localModelURL(for: asset)
        #expect(!FileManager.default.fileExists(atPath: target.path))
    }

    @Test func httpHubURLFailsClosedUnderAllowUnverified() async throws {
        // Host-based fail-closed includes plaintext schemes: an http://
        // Hub URL must not downgrade to unverified under allowUnverified.
        let (manager, root) = Self.makeManager()
        defer { try? FileManager.default.removeItem(at: root) }
        let asset = ModelAsset(
            id: "http-blob", displayName: "HTTP Blob", quantization: "Test",
            fileName: "model.gguf",
            downloadURL: URL(string: "http://huggingface.co/o/r/blob/main/model.gguf")!)
        await #expect(throws: ModelDownloadIntegrityError.missingChecksum) {
            try await manager.downloadLanguageModel(asset, verification: .allowUnverified) { _ in }
        }
    }

    @Test func existingOptionalProjectorWithoutDigestRequiresPolicy() async throws {
        // Optional + already present + non-Hub source: the default policy
        // must still demand a digest (mirroring verify()), even though
        // nothing needs downloading.
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let mainBytes = Data([1, 2, 3, 4, 5])
        let digest = SHA256.hash(data: mainBytes).map { String(format: "%02x", $0) }.joined()
        let manager = HuggingFaceModelAssetManager(
            applicationSupportDirectory: root,
            checksumResolver: { url in
                url.lastPathComponent == "mmproj.gguf"
                    ? nil
                    : .sha256(digest)
            })
        let projector = LanguageModelProjectorAsset(
            repositoryID: "test/repo", fileName: "mmproj.gguf",
            downloadURL: URL(string: "http://127.0.0.1:1/mmproj.gguf")!)
        let asset = ModelAsset(
            id: "opt-proj", displayName: "OP", quantization: "Test", fileName: "model.gguf",
            downloadURL: URL(string: "http://127.0.0.1:1/model.gguf")!,
            multimodalProjector: projector)
        let mainTarget = manager.localModelURL(for: asset)
        try FileManager.default.createDirectory(
            at: mainTarget.deletingLastPathComponent(), withIntermediateDirectories: true)
        try mainBytes.write(to: mainTarget)
        let projectorTarget = manager.localMultimodalProjectorURL(for: projector)
        try FileManager.default.createDirectory(
            at: projectorTarget.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data([9, 9, 9]).write(to: projectorTarget)
        await #expect(throws: ModelAssetError.verificationRequired("127.0.0.1")) {
            try await manager.downloadLanguageModel(asset) { _ in }
        }
        try await manager.downloadLanguageModel(asset, verification: .allowUnverified) { _ in }
        #expect(await manager.status(for: asset).isComplete)
    }

    @Test func catalogDownloadRequiresPolicyForNonHubURLs() async throws {
        let payload = Data([4, 3, 2, 1])
        let server = LocalRangeHTTPServer(payload: payload)
        let url = try server.start()
        defer { server.stop() }
        let (manager, root) = Self.makeManager()
        defer { try? FileManager.default.removeItem(at: root) }
        let asset = Self.makeAsset(url: url, byteCount: payload.count)
        await #expect(throws: ModelAssetError.verificationRequired("127.0.0.1")) {
            try await manager.downloadLanguageModel(asset) { _ in }
        }
        try await manager.downloadLanguageModel(asset, verification: .allowUnverified) { _ in }
        #expect(await manager.status(for: asset).isComplete)
    }

    @Test func requiredProjectorWithoutAssetIsInertAndEmptyFileIsMissing() async throws {
        let (manager, root) = Self.makeManager()
        defer { try? FileManager.default.removeItem(at: root) }
        let asset = ModelAsset(
            id: "no-projector", displayName: "NP", quantization: "Test", fileName: "model.gguf",
            downloadURL: URL(string: "https://huggingface.co/o/r/resolve/main/model.gguf")!,
            projectorIsRequired: true)
        let target = manager.localModelURL(for: asset)
        try FileManager.default.createDirectory(
            at: target.deletingLastPathComponent(), withIntermediateDirectories: true)
        #expect(await manager.status(for: asset).state == .missing)
        try Data().write(to: target)
        #expect(await manager.status(for: asset).state == .missing)
        try Data([1]).write(to: target)
        #expect(await manager.status(for: asset).isComplete)
    }

    @Test func corruptContentRangeFallsBackToSingleStream() async throws {
        let payload = Self.makePayload(768 * 1024)
        let server = LocalRangeHTTPServer(payload: payload)
        server.corruptRangeHeaders = true
        let url = try server.start()
        defer { server.stop() }
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let digest = SHA256.hash(data: payload).map { String(format: "%02x", $0) }.joined()
        let manager = HuggingFaceModelAssetManager(
            applicationSupportDirectory: root,
            checksumResolver: { _ in .sha256(digest) })
        let originalMinimum = HuggingFaceModelAssetManager.parallelDownloadMinimumBytes
        let originalChunkCount = HuggingFaceModelAssetManager.parallelDownloadChunkCount
        HuggingFaceModelAssetManager.parallelDownloadMinimumBytes = 512 * 1024
        HuggingFaceModelAssetManager.parallelDownloadChunkCount = 3
        defer {
            HuggingFaceModelAssetManager.parallelDownloadMinimumBytes = originalMinimum
            HuggingFaceModelAssetManager.parallelDownloadChunkCount = originalChunkCount
        }
        let asset = Self.makeAsset(url: url, byteCount: payload.count)
        try await manager.downloadLanguageModel(asset) { _ in }
        let downloaded = try Data(
            contentsOf: root.appendingPathComponent("Models").appendingPathComponent(
                "download-test.gguf"))
        #expect(downloaded == payload)
        // Pin the fallback itself: at least one range attempt was made and
        // rejected, then a full single-stream GET completed the file.
        // (Accepting the corrupt header and assembling ranges would leave
        // getRequestCount == rangeRequestCount.)
        #expect(server.rangeRequestCount >= 1)
        #expect(server.getRequestCount > server.rangeRequestCount)
    }

    @Test func verifyRemoteWithoutDigestThrowsUnderDefaultPolicy() async throws {
        let (manager, root) = Self.makeManager()
        defer { try? FileManager.default.removeItem(at: root) }
        let asset = Self.makeAsset(
            url: URL(string: "http://127.0.0.1:1/model.gguf")!, byteCount: 1)
        let target = manager.localModelURL(for: asset)
        try FileManager.default.createDirectory(
            at: target.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data([1]).write(to: target)
        await #expect(throws: ModelAssetError.verificationRequired("127.0.0.1")) {
            _ = try await manager.verify(asset)
        }
        #expect(try await manager.verify(asset, verification: .allowUnverified).isComplete)
    }
}
