import CryptoKit
import Darwin
import Foundation

/// Shared immutable model bytes, with a hard link retained by each consuming app.
/// Removing one app's link cannot invalidate another app's file or memory mapping.
public struct SharedModelStorage: Sendable {
    private let containerURL: URL?
    private let legacyDigest: @Sendable (URL) async throws -> String?
    public let clientIdentifier: String

    public init(appGroupIdentifier: String, clientIdentifier: String) {
        self.init(
            containerURL: FileManager.default.containerURL(
                forSecurityApplicationGroupIdentifier: appGroupIdentifier),
            clientIdentifier: clientIdentifier)
    }

    /// An injectable container keeps tests independent of signing and real model files.
    public init(containerURL: URL?, clientIdentifier: String) {
        self.init(
            containerURL: containerURL, clientIdentifier: clientIdentifier,
            legacyDigest: { try await Self.huggingFaceDigest($0) })
    }

    init(
        containerURL: URL?, clientIdentifier: String,
        legacyDigest: @escaping @Sendable (URL) async throws -> String?
    ) {
        self.containerURL = containerURL?.appendingPathComponent(
            "Library/Application Support/SharedModels/v1", isDirectory: true)
        self.clientIdentifier = clientIdentifier
        self.legacyDigest = legacyDigest
    }

    public var isAvailable: Bool { containerURL != nil }

    public func directory(fallback: URL) -> URL {
        containerURL?.appendingPathComponent(
            "Clients/\(Self.key(clientIdentifier))", isDirectory: true)
            ?? fallback
    }

    public func localURL(source: URL, legacyURL: URL, legacyDirectory: URL, projector: Bool = false)
        -> URL
    {
        guard isAvailable else { return legacyURL }
        let root = directory(fallback: legacyDirectory)
        if source.isFileURL {
            if Self.relativePath(source, in: root) != nil { return source }
            if let relative = Self.relativePath(source, in: legacyDirectory) {
                return root.appendingPathComponent(relative)
            }
            return source  // User-managed external files stay user-managed.
        }
        let namespace = projector ? "Models/MultimodalProjectors" : "Models"
        return root.appendingPathComponent(
            "\(namespace)/\(Self.key(source.absoluteString))/\(legacyURL.lastPathComponent)")
    }

    /// Reuse another app's download, or migrate a verified private download.
    /// Ordinary discovery skips busy assets; an explicit restore waits for their download.
    public func prepare(
        source: URL, legacyURL: URL, target: URL, expectedSize: Int64?, restore: Bool = false
    ) async throws {
        guard isAvailable, Self.relativePath(target, in: directory(fallback: target)) != nil else {
            return
        }
        let key = sourceKey(source, legacyURL: legacyURL, target: target)
        let lease: ModelStorageFileLock
        if restore {
            lease = try await lock("asset-\(key)")
        } else {
            guard let available = try ModelStorageFileLock.tryAcquire(lockURL("asset-\(key)"))
            else {
                return
            }
            lease = available
        }
        defer { lease.unlock() }
        try await prepareLocked(
            source: source, key: key, legacyURL: legacyURL, target: target,
            expectedSize: expectedSize,
            restore: restore)
    }

    public func download(
        source: URL, legacyURL: URL, target: URL, expectedSize: Int64?,
        fetch: @Sendable (URL) async throws -> Void
    ) async throws {
        try await download(
            source: source, legacyURL: legacyURL, target: target,
            expectedSize: expectedSize, checksum: nil, fetch: fetch)
    }

    func download(
        source: URL, legacyURL: URL, target: URL, expectedSize: Int64?,
        checksum: ModelFileChecksum?,
        fetch: @Sendable (URL) async throws -> Void
    ) async throws {
        guard isAvailable else { throw SharedModelStorageError.unavailable }
        let key = sourceKey(source, legacyURL: legacyURL, target: target)
        let lease = try await lock("asset-\(key)")
        defer { lease.unlock() }
        try await prepareLocked(
            source: source, key: key, legacyURL: legacyURL, target: target,
            expectedSize: expectedSize,
            restore: true)
        if complete(target, expectedSize: expectedSize) {
            do {
                try checksum?.verify(target)
                return
            } catch ModelDownloadIntegrityError.checksumMismatch
            { /* Replace only after a verified transfer. */  }
        }
        let staging = try root().appendingPathComponent("Staging/\(key)")
        try FileManager.default.createDirectory(
            at: staging.deletingLastPathComponent(), withIntermediateDirectories: true)
        // Only the holder of this source's process lock may touch its staging file.
        try? FileManager.default.removeItem(at: staging)
        defer { try? FileManager.default.removeItem(at: staging) }
        try await fetch(staging)
        try Task.checkCancellation()
        guard complete(staging, expectedSize: expectedSize) else {
            throw ModelAssetError.fileSizeMismatch
        }
        let blob = try Self.fingerprint(staging)
        if case .sha256(let expected) = checksum {
            guard blob.digest == expected else {
                throw ModelDownloadIntegrityError.checksumMismatch(
                    file: target.lastPathComponent, expected: expected, actual: blob.digest)
            }
        } else {
            try checksum?.verify(staging)
        }
        try await publish(staging, key: key, target: target, blob: blob)
    }

    private func recoverPublishedTarget(
        key: String, legacyURL: URL, target: URL, expectedSize: Int64?
    ) async throws -> Bool {
        if complete(target, expectedSize: expectedSize) {
            // Recover a crash between publishing the link and its reference.
            if try read(Reference.self, at: referenceURL(for: target)) == nil {
                try await publish(target, key: key, target: target)
            }
            // A previous migration may have committed its link before removing
            // the private copy. Never remove that copy based on size alone.
            if legacyURL != target, complete(legacyURL, expectedSize: expectedSize),
                let reference = try read(Reference.self, at: referenceURL(for: target)),
                try Self.fingerprint(legacyURL).digest == reference.blob.digest
            {
                try FileManager.default.removeItem(at: legacyURL)
            }
            return true
        }
        return false
    }

    public func remove(_ target: URL) async throws {
        guard isAvailable, Self.relativePath(target, in: directory(fallback: target)) != nil else {
            if FileManager.default.fileExists(atPath: target.path) {
                try FileManager.default.removeItem(at: target)
            }
            return
        }
        let referenceURL = referenceURL(for: target)
        guard let reference = try read(Reference.self, at: referenceURL) else {
            // Do not guess at ownership of an unrecognized file.
            return
        }
        let lease = try await lock("asset-\(reference.sourceKey)")
        defer { lease.unlock() }
        let metadata = try await lock("metadata")
        defer { metadata.unlock() }
        let tombstone = try removedURL(reference.sourceKey)
        try write(Data(), to: tombstone)
        if FileManager.default.fileExists(atPath: target.path) {
            try FileManager.default.removeItem(at: target)
        }
        try? FileManager.default.removeItem(at: referenceURL)
        try collectBlob(reference.blob)
    }

    struct Blob: Codable {
        let digest: String
        let size: Int64
    }

    private struct Reference: Codable {
        let sourceKey: String
        let blob: Blob
    }

    private func prepareLocked(
        source: URL, key: String, legacyURL: URL, target: URL, expectedSize: Int64?, restore: Bool
    ) async throws {
        let tombstone = try removedURL(key)
        if FileManager.default.fileExists(atPath: tombstone.path) {
            // A file copied back into this client's directory explicitly restores
            // a local asset. Remote discovery must still respect removals.
            guard restore || (source.isFileURL && complete(target, expectedSize: expectedSize))
            else { return }
            try FileManager.default.removeItem(at: tombstone)
        }
        if try await recoverPublishedTarget(
            key: key, legacyURL: legacyURL, target: target, expectedSize: expectedSize)
        {
            return
        }
        if complete(legacyURL, expectedSize: expectedSize) {
            if source.isFileURL {
                try await publish(legacyURL, key: key, target: target)
                return
            }
            // Legacy paths omit revisions. A size match or a hash of those bytes
            // cannot establish provenance; compare with this source's known digest.
            let expectedDigest: String?
            if let indexed = try read(Blob.self, at: indexURL(key)) {
                expectedDigest = indexed.digest
            } else {
                expectedDigest = try? await legacyDigest(source)
            }
            try Task.checkCancellation()
            if let expectedDigest {
                let blob = try Self.fingerprint(legacyURL)
                if blob.digest == expectedDigest {
                    try await publish(legacyURL, key: key, target: target, blob: blob)
                    return
                }
            }
        }
        let metadata = try await lock("metadata")
        defer { metadata.unlock() }
        if let blob = try read(Blob.self, at: indexURL(key)),
            complete(try blobURL(blob), expectedSize: expectedSize ?? blob.size)
        {
            try retain(blob, key: key, target: target)
        }
    }

    private func publish(_ source: URL, key: String, target: URL, blob: Blob? = nil) async throws {
        // Hash in bounded chunks before taking the metadata lock. Equal-sized but
        // different revisions must never be mistaken for the same model bytes.
        let blob = try blob ?? Self.fingerprint(source)
        try Task.checkCancellation()
        let metadata = try await lock("metadata")
        defer { metadata.unlock() }
        let destination = try blobURL(blob)
        let existingMatches =
            try complete(destination, expectedSize: blob.size)
            && Self.fingerprint(destination).digest == blob.digest
        if !existingMatches {
            try FileManager.default.createDirectory(
                at: destination.deletingLastPathComponent(), withIntermediateDirectories: true)
            let staging = destination.appendingPathExtension("partial")
            try? FileManager.default.removeItem(at: staging)
            defer { try? FileManager.default.removeItem(at: staging) }
            try FileManager.default.copyItem(at: source, to: staging)
            if FileManager.default.fileExists(atPath: destination.path) {
                try FileManager.default.removeItem(at: destination)
            }
            try FileManager.default.moveItem(at: staging, to: destination)
            try FileManager.default.setAttributes(
                [.posixPermissions: 0o444], ofItemAtPath: destination.path)
        }
        try write(JSONEncoder().encode(blob), to: indexURL(key))
        try retain(blob, key: key, target: target)
        // The shared copy and this app's reference are durable before deleting the
        // original. A crash before this point leaves the private download intact.
        if source != target { try FileManager.default.removeItem(at: source) }
    }

    private func retain(_ blob: Blob, key: String, target: URL) throws {
        let previous = try read(Reference.self, at: referenceURL(for: target))
        try FileManager.default.createDirectory(
            at: target.deletingLastPathComponent(), withIntermediateDirectories: true)
        let canonical = try blobURL(blob)
        let canonicalInode =
            try FileManager.default.attributesOfItem(atPath: canonical.path)[.systemFileNumber]
            as? NSNumber
        let targetInode =
            (try? FileManager.default.attributesOfItem(atPath: target.path))?[.systemFileNumber]
            as? NSNumber
        if canonicalInode != targetInode {
            if FileManager.default.fileExists(atPath: target.path) {
                try FileManager.default.removeItem(at: target)
            }
            try FileManager.default.linkItem(at: canonical, to: target)
        }
        try write(
            JSONEncoder().encode(Reference(sourceKey: key, blob: blob)),
            to: referenceURL(for: target))
        // The replacement link and reference are durable before retiring the
        // displaced bytes. Other clients' hard links keep their blob alive.
        if let previous, previous.blob.digest != blob.digest {
            try collectBlob(previous.blob)
        }
    }

    private func collectBlob(_ blob: Blob) throws {
        let url = try blobURL(blob)
        guard let attributes = try? FileManager.default.attributesOfItem(atPath: url.path),
            (attributes[.referenceCount] as? NSNumber)?.intValue == 1
        else { return }
        // Only the canonical link remains. No app retains this model anymore.
        try FileManager.default.removeItem(at: url)
    }

    private func sourceKey(_ source: URL, legacyURL: URL, target: URL) -> String {
        if let reference = try? read(Reference.self, at: referenceURL(for: target)) {
            return reference.sourceKey
        }
        if source.isFileURL { return Self.key("\(clientIdentifier):\(target.path)") }
        return Self.key(source.absoluteString)
    }

    private func root() throws -> URL {
        guard let containerURL else { throw SharedModelStorageError.unavailable }
        return containerURL
    }
    private func indexURL(_ key: String) throws -> URL {
        try root().appendingPathComponent("Index/\(key).json")
    }
    private func blobURL(_ blob: Blob) throws -> URL {
        try root().appendingPathComponent("Blobs/\(blob.digest)")
    }
    private func removedURL(_ key: String) throws -> URL {
        directory(fallback: try root()).appendingPathComponent("Removed/\(key)")
    }
    private func referenceURL(for target: URL) -> URL {
        let relative = Self.relativePath(target, in: directory(fallback: target)) ?? target.path
        return directory(fallback: target).appendingPathComponent(
            "References/\(Self.key(relative)).json")
    }
    private func read<T: Decodable>(_ type: T.Type, at url: URL) throws -> T? {
        guard FileManager.default.fileExists(atPath: url.path) else { return nil }
        return try JSONDecoder().decode(type, from: Data(contentsOf: url))
    }
    private func write(_ data: Data, to url: URL) throws {
        try FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try data.write(to: url, options: .atomic)
    }
    private func complete(_ url: URL, expectedSize: Int64?) -> Bool {
        guard let attributes = try? FileManager.default.attributesOfItem(atPath: url.path),
            attributes[.type] as? FileAttributeType == .typeRegular,
            let size = attributes[.size] as? NSNumber, size.int64Value > 0
        else { return false }
        return expectedSize.map { $0 == size.int64Value } ?? true
    }
    private static func relativePath(_ url: URL, in root: URL) -> String? {
        let prefix = root.standardizedFileURL.path + "/"
        guard url.standardizedFileURL.path.hasPrefix(prefix) else { return nil }
        return String(url.standardizedFileURL.path.dropFirst(prefix.count))
    }
    private static func key(_ value: String) -> String {
        SHA256.hash(data: Data(value.utf8)).map { String(format: "%02x", $0) }.joined()
    }

    static func huggingFaceDigest(
        _ source: URL, configuration: URLSessionConfiguration = .ephemeral
    ) async throws -> String? {
        let components = source.pathComponents
        guard source.scheme == "https", let host = source.host?.lowercased(),
            host == "huggingface.co" || host.hasSuffix(".huggingface.co"),
            let resolveIndex = components.firstIndex(of: "resolve"), resolveIndex > 1,
            components.count > resolveIndex + 2
        else {
            return nil
        }
        // The Hub's redirect contains the LFS SHA-256. Following it loses that
        // metadata and can expose a CDN ETag with a different meaning.
        let session = URLSession(
            configuration: configuration, delegate: ModelDigestRedirectDelegate(),
            delegateQueue: nil)
        defer { session.invalidateAndCancel() }
        var request = URLRequest(url: source, cachePolicy: .reloadIgnoringLocalCacheData)
        request.httpMethod = "HEAD"
        request.timeoutInterval = 10
        let (_, response) = try await session.data(for: request)
        guard let response = response as? HTTPURLResponse else { return nil }
        return huggingFaceDigest(in: response)
    }

    static func huggingFaceDigest(in response: HTTPURLResponse) -> String? {
        guard (200..<400).contains(response.statusCode),
            let etag = response.value(forHTTPHeaderField: "X-Linked-Etag")
                ?? response.value(forHTTPHeaderField: "ETag")
        else { return nil }
        let digest = etag.trimmingCharacters(in: CharacterSet(charactersIn: "\""))
        guard digest.count == 64,
            digest.utf8.allSatisfy({ (48...57).contains($0) || (97...102).contains($0) })
        else { return nil }
        return digest
    }
    static func fingerprint(_ url: URL) throws -> Blob {
        let file = try FileHandle(forReadingFrom: url)
        defer { try? file.close() }
        var hash = SHA256()
        var size: Int64 = 0
        while true {
            try Task.checkCancellation()
            // Foundation can autorelease the backing NSData. Swift's local
            // variable going out of scope does not release those buffers until
            // the pool drains; without this, a full model can accumulate here.
            let count = try autoreleasepool {
                guard let chunk = try file.read(upToCount: 4 * 1024 * 1024), !chunk.isEmpty else {
                    return 0
                }
                hash.update(data: chunk)
                return chunk.count
            }
            guard count > 0 else { break }
            size += Int64(count)
        }
        return Blob(digest: hash.finalize().map { String(format: "%02x", $0) }.joined(), size: size)
    }
    private func lock(_ name: String) async throws -> ModelStorageFileLock {
        try await ModelStorageFileLock.acquire(lockURL(name))
    }
    private func lockURL(_ name: String) throws -> URL {
        let url = try root().appendingPathComponent("Locks/\(name)")
        try FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        var rootURL = try root()
        var values = URLResourceValues()
        values.isExcludedFromBackup = true
        try rootURL.setResourceValues(values)
        return url
    }
}

private final class ModelDigestRedirectDelegate: NSObject, URLSessionTaskDelegate {
    func urlSession(
        _ session: URLSession, task: URLSessionTask,
        willPerformHTTPRedirection response: HTTPURLResponse, newRequest request: URLRequest,
        completionHandler: @escaping @Sendable (URLRequest?) -> Void
    ) {
        completionHandler(nil)
    }
}

/// POSIX locks coordinate separate app processes and are released by the OS on exit.
private final class ModelStorageFileLock: @unchecked Sendable {
    private let descriptor: Int32
    private init(_ descriptor: Int32) { self.descriptor = descriptor }
    private static func openLease(_ url: URL) throws -> ModelStorageFileLock {
        let descriptor = open(url.path, O_CREAT | O_RDWR | O_CLOEXEC, S_IRUSR | S_IWUSR)
        guard descriptor >= 0 else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
        return ModelStorageFileLock(descriptor)
    }
    private func tryLock() throws -> Bool {
        if flock(descriptor, LOCK_EX | LOCK_NB) == 0 { return true }
        guard errno == EWOULDBLOCK || errno == EAGAIN else {
            throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
        }
        return false
    }
    static func tryAcquire(_ url: URL) throws -> ModelStorageFileLock? {
        try Task.checkCancellation()
        let lease = try openLease(url)
        return try lease.tryLock() ? lease : nil
    }
    static func acquire(_ url: URL) async throws -> ModelStorageFileLock {
        let lease = try openLease(url)
        while try !lease.tryLock() {
            try await Task.sleep(for: .milliseconds(100))
        }
        try Task.checkCancellation()
        return lease
    }
    func unlock() { _ = flock(descriptor, LOCK_UN) }
    deinit { close(descriptor) }
}

public enum SharedModelStorageError: LocalizedError {
    case unavailable
    public var errorDescription: String? {
        "Shared model storage is unavailable. Check the app's configured App Group identifier and signing entitlement."
    }
}
