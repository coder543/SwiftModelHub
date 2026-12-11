import CryptoKit
import Darwin
import Foundation
import Testing

@testable import SwiftModelHub

struct SharedModelStorageTests {
    @Test func verifiedDownloadsRepairACorruptCanonicalBlobAndPreserveOnFailure() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let storage = SharedModelStorage(containerURL: root, clientIdentifier: "app")
        let source = URL(string: "https://example.com/weights")!
        let legacy = root.appendingPathComponent("legacy/weights")
        let target = storage.localURL(
            source: source, legacyURL: legacy, legacyDirectory: legacy.deletingLastPathComponent())
        let good = Data([1, 2, 3, 4])
        let bad = Data([4, 3, 2, 1])
        let checksum = ModelFileChecksum.sha256(Self.digest(good))
        try await storage.download(
            source: source, legacyURL: legacy, target: target, checksum: checksum
        ) {
            try good.write(to: $0)
        }
        try FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: target.path)
        let handle = try FileHandle(forWritingTo: target)
        try handle.write(contentsOf: bad)
        try handle.close()
        await #expect(throws: ModelDownloadIntegrityError.self) {
            try await storage.download(
                source: source, legacyURL: legacy, target: target,
                checksum: checksum
            ) {
                try bad.write(to: $0)
            }
        }
        #expect(try Data(contentsOf: target) == bad)
        try await storage.download(
            source: source, legacyURL: legacy, target: target, checksum: checksum
        ) {
            try good.write(to: $0)
        }
        #expect(try Data(contentsOf: target) == good)
    }

    @Test(arguments: ["gguf", "litertlm"])
    func legacyHuggingFaceModelsMigrateAfterMetadataVerification(fileExtension: String) async throws
    {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let privateDirectory = root.appendingPathComponent("private")
        let storage = SharedModelStorage(
            containerURL: root.appendingPathComponent("group"), clientIdentifier: "first",
            legacyDigest: { source in
                let configuration = URLSessionConfiguration.ephemeral
                configuration.protocolClasses = [LegacyMetadataURLProtocol.self]
                return try await SharedModelStorage.huggingFaceChecksum(
                    source, configuration: configuration)
            })
        let model = ModelAsset(
            id: "legacy", displayName: "Legacy", quantization: "Q4",
            fileName: "model.\(fileExtension)",
            downloadURL: URL(
                string: "https://huggingface.co/test/repo/resolve/pinned/model.\(fileExtension)")!)
        let oldManager = HuggingFaceModelAssetManager(applicationSupportDirectory: privateDirectory)
        let legacy = await oldManager.localModelURL(for: model)
        try put(Data([1, 2, 3, 4]), at: legacy)
        let manager = HuggingFaceModelAssetManager(
            applicationSupportDirectory: privateDirectory, sharedStorage: storage)
        #expect(await manager.status(for: model).isComplete)
        let migrated = await manager.localModelURL(for: model)
        #expect(try Data(contentsOf: migrated) == Data([1, 2, 3, 4]))
        #expect(!FileManager.default.fileExists(atPath: legacy.path))
        let second = HuggingFaceModelAssetManager(
            applicationSupportDirectory: root.appendingPathComponent("second"),
            sharedStorage: .init(
                containerURL: root.appendingPathComponent("group"), clientIdentifier: "second"))
        #expect(await second.status(for: model).isComplete)
        #expect(try inode(migrated) == inode(await second.localModelURL(for: model)))
    }

    @Test(arguments: [
        "https://example.com/test/repo/resolve/main/model.litertlm",
        "http://huggingface.co/test/repo/resolve/main/model.litertlm",
        "https://huggingface.co/test/repo/blob/main/model.litertlm",
        "https://huggingface.co/test/repo/resolve/main",
    ])
    func legacyDigestLookupRequiresAHuggingFaceResolveURL(source: String) async throws {
        let configuration = URLSessionConfiguration.ephemeral
        configuration.protocolClasses = [LegacyMetadataURLProtocol.self]
        #expect(
            try await SharedModelStorage.huggingFaceChecksum(
                URL(string: source)!, configuration: configuration) == nil)
    }

    @Test func fingerprintDoesNotRetainReadBuffersUntilTheOuterPoolDrains() throws {
        let file = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: file) }
        #expect(FileManager.default.createFile(atPath: file.path, contents: nil))
        let writer = try FileHandle(forWritingTo: file)
        let fileSize: UInt64 = 128 * 1024 * 1024
        try writer.truncate(atOffset: fileSize)
        try writer.close()

        try autoreleasepool {
            var before = malloc_statistics_t()
            malloc_zone_statistics(nil, &before)
            let fingerprint = try SharedModelStorage.fingerprint(file)
            var after = malloc_statistics_t()
            malloc_zone_statistics(nil, &after)
            #expect(fingerprint.size == Int64(fileSize))
            // Allow substantial test-runner noise, but not retention of the
            // entire 128 MiB file. The former loop retains every 4 MiB read.
            #expect(Int64(after.size_in_use) - Int64(before.size_in_use) < 64 * 1024 * 1024)
        }
    }

    private func model(_ revision: String = "abc", projector: LanguageModelProjectorAsset? = nil)
        -> ModelAsset
    {
        ModelAsset(
            id: "model", displayName: "Model", quantization: "Q4", fileName: "model.gguf",
            downloadURL: URL(
                string: "https://huggingface.co/test/repo/resolve/\(revision)/model.gguf")!,
            projectorIsRequired: projector != nil,
            multimodalProjector: projector)
    }

    private func put(_ bytes: Data, at url: URL) throws {
        try FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try bytes.write(to: url)
    }

    private func inode(_ url: URL) throws -> UInt64 {
        try #require(
            FileManager.default.attributesOfItem(atPath: url.path)[.systemFileNumber] as? NSNumber
        ).uint64Value
    }

    @Test func migratesAndRetainsOnePhysicalCopyForTwoApps() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let firstStore = SharedModelStorage(
            containerURL: root.appendingPathComponent("group"), clientIdentifier: "first",
            legacyDigest: { _ in try ModelFileChecksum(sha256: Self.digest(Data([1, 2, 3, 4]))) })
        let secondStore = SharedModelStorage(
            containerURL: root.appendingPathComponent("group"), clientIdentifier: "second")
        let first = HuggingFaceModelAssetManager(
            catalog: [],
            applicationSupportDirectory: root.appendingPathComponent("first"),
            sharedStorage: firstStore,
            checksumResolver: { _ in .sha256(Self.digest(Data([1, 2, 3, 4]))) })
        let second = HuggingFaceModelAssetManager(
            applicationSupportDirectory: root.appendingPathComponent("second"),
            sharedStorage: secondStore
        )
        let asset = model()
        let firstLegacy = root.appendingPathComponent("first/Models/test/repo/model.gguf")
        let secondLegacy = root.appendingPathComponent("second/Models/test/repo/model.gguf")
        try put(Data([1, 2, 3, 4]), at: firstLegacy)
        try put(Data([1, 2, 3, 4]), at: secondLegacy)
        #expect(await first.status(for: asset).isComplete)
        #expect(await second.status(for: asset).isComplete)
        let firstURL = await first.localModelURL(for: asset)
        let secondURL = await second.localModelURL(for: asset)
        #expect(firstURL != secondURL)
        #expect(try inode(firstURL) == inode(secondURL))
        #expect(!FileManager.default.fileExists(atPath: firstLegacy.path))
        #expect(!FileManager.default.fileExists(atPath: secondLegacy.path))
        #expect(
            try FileManager.default.attributesOfItem(atPath: firstURL.path)[.referenceCount]
                as? NSNumber
                == 3)

        try await first.deleteLanguageModel(asset)
        #expect(!(await first.status(for: asset).isComplete))  // Refresh must not undo a removal.
        #expect(await second.status(for: asset).isComplete)
        #expect(try Data(contentsOf: secondURL) == Data([1, 2, 3, 4]))
        // Explicitly adding it again reuses the other app's bytes without networking.
        try await first.downloadLanguageModel(asset) { _ in }
        #expect(await first.status(for: asset).isComplete)
        #expect(try inode(firstURL) == inode(secondURL))
        try await first.deleteLanguageModel(asset)
        try await second.deleteLanguageModel(asset)
        let blobs = root.appendingPathComponent(
            "group/Library/Application Support/SharedModels/v1/Blobs")
        #expect(try FileManager.default.contentsOfDirectory(atPath: blobs.path).isEmpty)
    }

    @Test func sameFileNameAndSizeDoNotConflateDifferentRevisions() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let storage = SharedModelStorage(containerURL: root, clientIdentifier: "app")
        let legacy = root.appendingPathComponent("old")
        let a = model("abc")
        let b = model("def")
        let aURL = storage.localURL(
            source: a.downloadURL, legacyURL: legacy.appendingPathComponent(a.fileName),
            legacyDirectory: legacy)
        let bURL = storage.localURL(
            source: b.downloadURL, legacyURL: legacy.appendingPathComponent(b.fileName),
            legacyDirectory: legacy)
        try await storage.download(
            source: a.downloadURL, legacyURL: legacy.appendingPathComponent(a.fileName),
            target: aURL, checksum: .sha256(Self.digest(Data([1, 2, 3, 4])))
        ) { target in
            try Data([1, 2, 3, 4]).write(to: target)
        }
        try await storage.download(
            source: b.downloadURL, legacyURL: legacy.appendingPathComponent(b.fileName),
            target: bURL, checksum: .sha256(Self.digest(Data([4, 3, 2, 1])))
        ) { target in
            try Data([4, 3, 2, 1]).write(to: target)
        }
        #expect(aURL != bURL)
        #expect(try inode(aURL) != inode(bURL))
        #expect(try Data(contentsOf: aURL) == Data([1, 2, 3, 4]))
        #expect(try Data(contentsOf: bURL) == Data([4, 3, 2, 1]))
    }

    private static func digest(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    @Test(arguments: ["missing", "mismatch", "offline"])
    func unverifiedLegacyRevisionIsNotPublished(verification: String) async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let requested = model("new-revision").downloadURL
        let requestedBytes = Data([4, 3, 2, 1])
        let oldBytes = Data([1, 2, 3, 4])
        let legacy = root.appendingPathComponent("old/model.gguf")
        try put(oldBytes, at: legacy)
        let first = SharedModelStorage(
            containerURL: root, clientIdentifier: "first",
            legacyDigest: { source in
                #expect(source == requested)
                if verification == "offline" { throw URLError(.notConnectedToInternet) }
                if verification == "missing" { return nil }
                return try ModelFileChecksum(sha256: Self.digest(requestedBytes))
            })
        let second = SharedModelStorage(containerURL: root, clientIdentifier: "second")
        let target = first.localURL(
            source: requested, legacyURL: legacy,
            legacyDirectory: legacy.deletingLastPathComponent())
        let secondLegacy = root.appendingPathComponent("second/model.gguf")
        let secondTarget = second.localURL(
            source: requested, legacyURL: secondLegacy,
            legacyDirectory: secondLegacy.deletingLastPathComponent())
        try await first.prepare(
            source: requested, legacyURL: legacy, target: target)
        try await second.prepare(
            source: requested, legacyURL: secondLegacy, target: secondTarget)
        #expect(!FileManager.default.fileExists(atPath: target.path))
        #expect(!FileManager.default.fileExists(atPath: secondTarget.path))
        #expect(try Data(contentsOf: legacy) == oldBytes)

        let fetches = FetchCounter()
        try await first.download(
            source: requested, legacyURL: legacy, target: target,
            checksum: .sha256(Self.digest(requestedBytes))
        ) {
            await fetches.increment()
            try requestedBytes.write(to: $0)
        }
        try await second.download(
            source: requested, legacyURL: secondLegacy, target: secondTarget,
            checksum: .sha256(Self.digest(requestedBytes))
        ) {
            await fetches.increment()
            try requestedBytes.write(to: $0)
        }
        #expect(await fetches.count == 1)
        #expect(try Data(contentsOf: secondTarget) == requestedBytes)
        #expect(try inode(target) == inode(secondTarget))
        #expect(try Data(contentsOf: legacy) == oldBytes)
    }

    @Test func huggingFaceMetadataParsesSHA256Digest() throws {
        let url = model().downloadURL
        let digest = Self.digest(Data([1, 2, 3, 4]))
        for status in [200, 302] {
            let response = try #require(
                HTTPURLResponse(
                    url: url, statusCode: status, httpVersion: nil,
                    headerFields: ["X-Linked-Etag": "\"\(digest)\"", "ETag": "pointer-sha1"]))
            #expect(ModelFileChecksum.fromHuggingFace(response) == .sha256(digest))
        }
        for etag in ["pointer-sha1", String(repeating: "g", count: 64), "W/\"\(digest)\"", ""] {
            let response = try #require(
                HTTPURLResponse(
                    url: url, statusCode: 200, httpVersion: nil, headerFields: ["ETag": etag]))
            #expect(ModelFileChecksum.fromHuggingFace(response) == nil)
        }
        let failure = try #require(
            HTTPURLResponse(
                url: url, statusCode: 404, httpVersion: nil, headerFields: ["X-Linked-Etag": digest]
            ))
        #expect(ModelFileChecksum.fromHuggingFace(failure) == nil)
    }

    @Test func concurrentClientsOnlyFetchOnce() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let source = model().downloadURL
        let counter = FetchCounter()
        let first = SharedModelStorage(containerURL: root, clientIdentifier: "first")
        let second = SharedModelStorage(containerURL: root, clientIdentifier: "second")
        let legacy = root.appendingPathComponent("old/model.gguf")
        let a = first.localURL(
            source: source, legacyURL: legacy, legacyDirectory: root.appendingPathComponent("old"))
        let b = second.localURL(
            source: source, legacyURL: legacy, legacyDirectory: root.appendingPathComponent("old"))
        let fetch: @Sendable (URL) async throws -> Void = { url in
            await counter.increment()
            try await Task.sleep(for: .milliseconds(150))
            try Data([1, 2, 3, 4]).write(to: url)
        }
        async let one: Void = first.download(
            source: source, legacyURL: legacy, target: a,
            checksum: .sha256(Self.digest(Data([1, 2, 3, 4]))), fetch: fetch)
        async let two: Void = second.download(
            source: source, legacyURL: legacy, target: b,
            checksum: .sha256(Self.digest(Data([1, 2, 3, 4]))), fetch: fetch)
        _ = try await (one, two)
        #expect(await counter.count == 1)
        #expect(try inode(a) == inode(b))
    }

    @Test(.timeLimit(.minutes(1)), arguments: [false, true])
    func statusDoesNotWaitForAnActiveSharedDownload(otherClient: Bool) async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let first = SharedModelStorage(containerURL: root, clientIdentifier: "first")
        let reader =
            otherClient
            ? SharedModelStorage(containerURL: root, clientIdentifier: "second") : first
        let asset = model()
        let manager = HuggingFaceModelAssetManager(
            catalog: [asset], applicationSupportDirectory: root.appendingPathComponent("reader"),
            sharedStorage: reader)
        let legacy = root.appendingPathComponent("old/model.gguf")
        let target = first.localURL(
            source: asset.downloadURL, legacyURL: legacy,
            legacyDirectory: legacy.deletingLastPathComponent())
        let (started, signalStart) = AsyncStream<Void>.makeStream()
        let (release, signalRelease) = AsyncStream<Void>.makeStream()
        defer {
            signalStart.finish()
            signalRelease.finish()
        }
        let download = Task {
            try await first.download(
                source: asset.downloadURL, legacyURL: legacy, target: target,
                checksum: .sha256(Self.digest(Data([1, 2, 3, 4])))
            ) { url in
                signalStart.yield(())
                for await _ in release { break }
                try Data([1, 2, 3, 4]).write(to: url)
            }
        }
        for await _ in started { break }
        let completed = FetchCounter()
        let query = Task {
            let result = await manager.statuses()
            await completed.increment()
            return result
        }
        // The fetch stays gated until after this assertion. A regression fails
        // within two seconds, then releases and joins both tasks without hanging.
        let deadline = ContinuousClock.now.advanced(by: .seconds(2))
        while await completed.count == 0, ContinuousClock.now < deadline {
            try? await Task.sleep(for: .milliseconds(10))
        }
        #expect(await completed.count == 1)
        signalRelease.finish()
        try await download.value
        #expect(await query.value.first?.isComplete == false)
        // A later refresh adopts the now-published file without another fetch.
        #expect(await manager.status(for: asset).isComplete)
        #expect(try inode(await manager.localModelURL(for: asset)) == inode(target))
    }

    @Test(arguments: [false, true])
    func discoveredSharedRootFilesCanBeDeleted(queryStatus: Bool) async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let storage = SharedModelStorage(containerURL: root, clientIdentifier: "app")
        let manager = HuggingFaceModelAssetManager(
            applicationSupportDirectory: root.appendingPathComponent("legacy"),
            sharedStorage: storage)
        let target = storage.directory(fallback: root).appendingPathComponent("Models/local.gguf")
        try put(Data([1, 2, 3, 4]), at: target)
        let discovered = await manager.discoveredLocalModels(excluding: [])
        let asset = try #require(discovered.first)
        #expect(discovered.count == 1)
        #expect(try inode(await manager.localModelURL(for: asset)) == inode(target))
        if queryStatus { #expect(await manager.status(for: asset).isComplete) }
        try await manager.deleteLanguageModel(asset)
        #expect(!FileManager.default.fileExists(atPath: target.path))
        #expect(await manager.discoveredLocalModels(excluding: []).isEmpty)
        let blobs = root.appendingPathComponent("Library/Application Support/SharedModels/v1/Blobs")
        #expect(try FileManager.default.contentsOfDirectory(atPath: blobs.path).isEmpty)

        // Copying a replacement to the same path must restore ownership, even
        // after a refresh has observed the previous file's deletion.
        try put(Data([4, 3, 2, 1]), at: target)
        if queryStatus { #expect(await manager.status(for: asset).isComplete) }
        let restored = try #require(await manager.discoveredLocalModels(excluding: []).first)
        #expect(restored.id == asset.id)
        #expect(try Data(contentsOf: target) == Data([4, 3, 2, 1]))
        try await manager.deleteLanguageModel(restored)
        #expect(!FileManager.default.fileExists(atPath: target.path))
        #expect(try FileManager.default.contentsOfDirectory(atPath: blobs.path).isEmpty)
    }

    @Test func statusRegistersSharedRootFilesWithoutAdoptingExternalFiles() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let storage = SharedModelStorage(containerURL: root, clientIdentifier: "app")
        let manager = HuggingFaceModelAssetManager(
            applicationSupportDirectory: root.appendingPathComponent("legacy"),
            sharedStorage: storage)
        let shared = storage.directory(fallback: root).appendingPathComponent("Models/local.gguf")
        let external = root.appendingPathComponent("external.gguf")
        for target in [shared, external] {
            try put(Data([1, 2, 3, 4]), at: target)
            let asset = ModelAsset(
                id: target.path, displayName: "Local", quantization: "Q4",
                fileName: target.lastPathComponent, downloadURL: target)
            #expect(await manager.status(for: asset).isComplete)
            let links =
                try FileManager.default.attributesOfItem(atPath: target.path)[.referenceCount]
                as? NSNumber
            #expect(links?.intValue == (target == shared ? 2 : 1))
        }
    }

    @Test(arguments: [false, true])
    func replacingAReferenceCollectsOnlyUnretainedBlobs(otherClient: Bool) async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let first = SharedModelStorage(containerURL: root, clientIdentifier: "first")
        let second = SharedModelStorage(containerURL: root, clientIdentifier: "second")
        let source = model().downloadURL
        let legacy = root.appendingPathComponent("old/model.gguf")
        let target = first.localURL(
            source: source, legacyURL: legacy, legacyDirectory: legacy.deletingLastPathComponent())
        let retained = second.localURL(
            source: source, legacyURL: legacy, legacyDirectory: legacy.deletingLastPathComponent())
        try await first.download(
            source: source, legacyURL: legacy, target: target,
            checksum: .sha256(Self.digest(Data([1, 2, 3, 4])))
        ) {
            try Data([1, 2, 3, 4]).write(to: $0)
        }
        if otherClient {
            try await second.prepare(
                source: source, legacyURL: legacy, target: retained)
        }
        try await first.download(
            source: source, legacyURL: legacy, target: target,
            checksum: .sha256(Self.digest(Data([5, 6, 7, 8, 9])))
        ) {
            try Data([5, 6, 7, 8, 9]).write(to: $0)
        }
        #expect(try Data(contentsOf: target) == Data([5, 6, 7, 8, 9]))
        let blobs = root.appendingPathComponent("Library/Application Support/SharedModels/v1/Blobs")
        #expect(
            try FileManager.default.contentsOfDirectory(atPath: blobs.path).count
                == (otherClient ? 2 : 1)
        )
        try await first.remove(target)
        #expect(
            try FileManager.default.contentsOfDirectory(atPath: blobs.path).count
                == (otherClient ? 1 : 0)
        )
        if otherClient {
            #expect(try Data(contentsOf: retained) == Data([1, 2, 3, 4]))
            try await second.remove(retained)
        }
        #expect(try FileManager.default.contentsOfDirectory(atPath: blobs.path).isEmpty)
    }

    @Test func rejectedDownloadDoesNotBecomeVisibleAndCanBeRetried() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let storage = SharedModelStorage(containerURL: root, clientIdentifier: "app")
        let source = model().downloadURL
        let legacy = root.appendingPathComponent("old/model.gguf")
        let target = storage.localURL(
            source: source, legacyURL: legacy, legacyDirectory: root.appendingPathComponent("old"))
        await #expect(throws: ModelDownloadIntegrityError.self) {
            try await storage.download(
                source: source, legacyURL: legacy, target: target,
                checksum: .sha256(Self.digest(Data([1, 2, 3, 4])))
            ) {
                try Data([1, 2]).write(to: $0)
            }
        }
        #expect(!FileManager.default.fileExists(atPath: target.path))
        try await storage.download(
            source: source, legacyURL: legacy, target: target,
            checksum: .sha256(Self.digest(Data([1, 2, 3, 4])))
        ) {
            try Data([1, 2, 3, 4]).write(to: $0)
        }
        #expect(try Data(contentsOf: target) == Data([1, 2, 3, 4]))
    }

    @Test func interruptedPublicationRecoversReferencesAndRemovesDuplicateLegacyCopy() async throws
    {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let storage = SharedModelStorage(containerURL: root, clientIdentifier: "app")
        let source = model().downloadURL
        let legacy = root.appendingPathComponent("old/model.gguf")
        let target = storage.localURL(
            source: source, legacyURL: legacy, legacyDirectory: root.appendingPathComponent("old"))
        let bytes = Data([1, 2, 3, 4])
        // Simulate interruption after publishing the target but before recording
        // ownership or removing the original private file.
        try put(bytes, at: target)
        try put(bytes, at: legacy)
        try await storage.prepare(
            source: source, legacyURL: legacy, target: target)
        #expect(!FileManager.default.fileExists(atPath: legacy.path))
        #expect(try Data(contentsOf: target) == bytes)
        try await storage.remove(target)
        #expect(!FileManager.default.fileExists(atPath: target.path))
        let blobs = root.appendingPathComponent("Library/Application Support/SharedModels/v1/Blobs")
        #expect(try FileManager.default.contentsOfDirectory(atPath: blobs.path).isEmpty)
    }

    @Test func projectorCleanupCannotDeleteAnotherAppsProjector() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let projector = LanguageModelProjectorAsset(
            repositoryID: "test/repo", fileName: "mmproj.gguf",
            downloadURL: URL(string: "https://huggingface.co/test/repo/resolve/abc/mmproj.gguf")!)
        let asset = model(projector: projector)
        let first = HuggingFaceModelAssetManager(
            applicationSupportDirectory: root.appendingPathComponent("first"),
            sharedStorage: .init(
                containerURL: root.appendingPathComponent("group"), clientIdentifier: "first",
                legacyDigest: { source in
                    try ModelFileChecksum(
                        sha256: Self.digest(
                            source.lastPathComponent == "mmproj.gguf"
                                ? Data([5, 6, 7, 8]) : Data([1, 2, 3, 4])))
                }))
        let second = HuggingFaceModelAssetManager(
            applicationSupportDirectory: root.appendingPathComponent("second"),
            sharedStorage: .init(
                containerURL: root.appendingPathComponent("group"), clientIdentifier: "second"))
        try put(
            Data([1, 2, 3, 4]), at: root.appendingPathComponent("first/Models/test/repo/model.gguf")
        )
        try put(
            Data([5, 6, 7, 8]),
            at: root.appendingPathComponent(
                "first/Models/MultimodalProjectors/test_repo/mmproj.gguf"))
        _ = await first.status(for: asset)
        _ = await second.status(for: asset)
        let secondProjector = await second.localMultimodalProjectorURL(for: projector)
        try await first.deleteLanguageModel(asset)
        #expect(await second.status(for: asset).multimodalProjectorURL == secondProjector)
        #expect(try Data(contentsOf: secondProjector) == Data([5, 6, 7, 8]))
    }

    @Test func hubMetadataProbeNormalizesCancellation() async throws {
        // URLSession surfaces cancellation as URLError(-999), not
        // CancellationError; the metadata boundary must normalize it so
        // every caller sees the one documented spelling.
        let configuration = URLSessionConfiguration.ephemeral
        configuration.protocolClasses = [DelayedMetadataURLProtocol.self]
        let source = URL(string: "https://huggingface.co/test/repo/resolve/main/model.gguf")!
        let task = Task {
            try await SharedModelStorage.huggingFaceChecksum(source, configuration: configuration)
        }
        try await Task.sleep(for: .milliseconds(50))
        task.cancel()
        do {
            _ = try await task.value
            Issue.record("Expected cancellation during metadata probe")
        } catch is CancellationError {
        }
    }

    @Test func gitBlobLegacyFileMigratesAfterBlobVerification() async throws {
        // Non-LFS legacy files carry a Git blob SHA-1, which can never equal
        // a SHA-256 fingerprint; migration must verify via the checksum.
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let bytes = Data([1, 2, 3, 4])
        var blobHash = Insecure.SHA1()
        blobHash.update(data: Data("blob \(bytes.count)\0".utf8))
        blobHash.update(data: bytes)
        let blobDigest = blobHash.finalize().map { String(format: "%02x", $0) }.joined()
        let storage = SharedModelStorage(
            containerURL: root.appendingPathComponent("group"), clientIdentifier: "first",
            legacyDigest: { _ in .gitBlobSHA1(blobDigest) })
        let source = URL(string: "https://huggingface.co/test/repo/resolve/pinned/model.gguf")!
        let legacy = root.appendingPathComponent("old/model.gguf")
        try put(bytes, at: legacy)
        let target = storage.localURL(
            source: source, legacyURL: legacy,
            legacyDirectory: legacy.deletingLastPathComponent())
        try await storage.prepare(source: source, legacyURL: legacy, target: target)
        #expect(try Data(contentsOf: target) == bytes)
        #expect(!FileManager.default.fileExists(atPath: legacy.path))
    }
}

private actor FetchCounter {
    private(set) var count = 0
    func increment() { count += 1 }
}

private final class DelayedMetadataURLProtocol: URLProtocol, @unchecked Sendable {
    private let lock = NSLock()
    private var stopped = false
    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
    override func startLoading() {
        DispatchQueue.global().asyncAfter(deadline: .now() + 0.5) { [weak self] in
            guard let self else { return }
            let isStopped = lock.withLock { stopped }
            guard !isStopped, let url = request.url else { return }
            let digest = SHA256.hash(data: Data([1, 2, 3, 4])).map { String(format: "%02x", $0) }
                .joined()
            guard
                let response = HTTPURLResponse(
                    url: url, statusCode: 200, httpVersion: "HTTP/1.1",
                    headerFields: ["X-Linked-Etag": "\"\(digest)\"", "Content-Length": "4"])
            else { return }
            client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
            client?.urlProtocolDidFinishLoading(self)
        }
    }
    override func stopLoading() {
        lock.withLock { stopped = true }
    }
}

private final class LegacyMetadataURLProtocol: URLProtocol, @unchecked Sendable {
    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
    override func startLoading() {
        #expect(request.httpMethod == "HEAD")
        let digest = SHA256.hash(data: Data([1, 2, 3, 4])).map { String(format: "%02x", $0) }
            .joined()
        let response = HTTPURLResponse(
            url: request.url!, statusCode: 200, httpVersion: "HTTP/1.1",
            headerFields: ["X-Linked-Etag": "\"\(digest)\"", "Content-Length": "4"])!
        client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
        client?.urlProtocolDidFinishLoading(self)
    }
    override func stopLoading() {}
}
