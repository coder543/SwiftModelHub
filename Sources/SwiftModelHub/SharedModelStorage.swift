import CryptoKit
import Darwin
import Foundation

/// Shared immutable model bytes, with a hard link retained by each consuming app.
/// Removing one app's link cannot invalidate another app's file or memory mapping.
///
/// `clientIdentifier` is the app-configured storage namespace: it keys this
/// client's directory and salts local-file source keys. Apps that intend to
/// share one directory configure the same identifier; everyone else uses a
/// distinct one. No identifier is reserved by the hub.
public struct SharedModelStorage: Sendable {
    private let containerURL: URL?
    private let legacyDigest: @Sendable (URL) async throws -> ModelFileChecksum?
    public let clientIdentifier: String

    /// Alias emphasizing the namespace role of `clientIdentifier`.
    public var storageNamespace: String { clientIdentifier }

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
            legacyDigest: { try await Self.huggingFaceChecksum($0) })
    }

    init(
        containerURL: URL?, clientIdentifier: String,
        legacyDigest: @escaping @Sendable (URL) async throws -> ModelFileChecksum?
    ) {
        self.containerURL = containerURL?.appendingPathComponent(
            "Library/Application Support/SharedModels/v1", isDirectory: true)
        self.clientIdentifier = clientIdentifier
        self.legacyDigest = legacyDigest
    }

    public var isAvailable: Bool { containerURL != nil }

    /// This client's root (`Clients/<hash(clientIdentifier)>` in the shared
    /// container). Append your own subfolder for app-specific content.
    /// When shared storage is unavailable the fallback is returned verbatim,
    /// so the fallback layout differs from the shared layout — callers that
    /// need consistent private layout should pass a directory already
    /// shaped like the one they want.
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
    /// Internal machinery for `HuggingFaceModelAssetManager`; not public API.
    func prepare(
        source: URL, legacyURL: URL, target: URL, restore: Bool = false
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
            restore: restore)
    }

    func download(
        source: URL, legacyURL: URL, target: URL,
        checksum: ModelFileChecksum?,
        fetch: @Sendable (URL) async throws -> Void
    ) async throws {
        guard isAvailable else { throw SharedModelStorageError.unavailable }
        if ModelFileChecksum.isHubHost(source), checksum == nil {
            throw ModelDownloadIntegrityError.missingChecksum
        }
        let key = sourceKey(source, legacyURL: legacyURL, target: target)
        let lease = try await lock("asset-\(key)")
        defer { lease.unlock() }
        try await prepareLocked(
            source: source, key: key, legacyURL: legacyURL, target: target,
            restore: true)
        if hasNonEmptyFile(target) {
            if let checksum {
                do {
                    try await checksum.verify(offActor: target)
                    return
                } catch ModelDownloadIntegrityError.checksumMismatch
                { /* Replace only after a verified transfer. */  }
            } else {
                try Task.checkCancellation()
                return
            }
        }
        let staging = try root().appendingPathComponent("Staging/\(key)")
        try FileManager.default.createDirectory(
            at: staging.deletingLastPathComponent(), withIntermediateDirectories: true)
        // Only the holder of this source's process lock may touch its staging file.
        try? FileManager.default.removeItem(at: staging)
        defer { try? FileManager.default.removeItem(at: staging) }
        try await fetch(staging)
        try Task.checkCancellation()
        let blob = try await Self.fingerprintOffActor(staging)
        if case .sha256(let expected) = checksum {
            guard blob.digest == expected else {
                throw ModelDownloadIntegrityError.checksumMismatch(
                    file: target.lastPathComponent, expected: expected, actual: blob.digest)
            }
        } else if let checksum {
            try await checksum.verify(offActor: staging)
        }
        try await publish(staging, key: key, target: target, knownBlob: blob)
    }

    private func recoverPublishedTarget(
        key: String, legacyURL: URL, target: URL
    ) async throws -> Bool {
        if hasNonEmptyFile(target) {
            // Recover a crash between publishing the link and its reference.
            if try read(Reference.self, at: referenceURL(for: target)) == nil {
                try await publish(target, key: key, target: target)
            }
            // A previous migration may have committed its link before removing
            // the private copy. Never remove that copy based on size alone.
            if legacyURL != target, isRegularFile(legacyURL),
                let reference = try read(Reference.self, at: referenceURL(for: target)),
                try await Self.fingerprintOffActor(legacyURL).digest == reference.blob.digest
            {
                try FileManager.default.removeItem(at: legacyURL)
            }
            return true
        }
        return false
    }

    /// Internal: manager-driven removal only. The unavailable/outside-client
    /// branch deletes plain files for legacy private layouts; exposing that
    /// as public API would let any caller delete arbitrary paths.
    func remove(_ target: URL) async throws {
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
        source: URL, key: String, legacyURL: URL, target: URL, restore: Bool
    ) async throws {
        let tombstone = try removedURL(key)
        if FileManager.default.fileExists(atPath: tombstone.path) {
            // A file copied back into this client's directory explicitly restores
            // a local asset. Remote discovery must still respect removals.
            guard restore || (source.isFileURL && hasNonEmptyFile(target))
            else { return }
            try FileManager.default.removeItem(at: tombstone)
        }
        if try await recoverPublishedTarget(
            key: key, legacyURL: legacyURL, target: target)
        {
            return
        }
        if hasNonEmptyFile(legacyURL) {
            if source.isFileURL {
                try await publish(legacyURL, key: key, target: target)
                return
            }
            // Legacy paths omit revisions. A size match or a hash of those bytes
            // cannot establish provenance; compare with this source's known digest.
            // Indexed blobs are always SHA-256 fingerprints. A Hub lookup may
            // instead yield a Git blob SHA-1 for non-LFS files, which the
            // fingerprint can never equal — verify with the checksum itself
            // so both digest families can migrate.
            if let indexed = try read(Blob.self, at: indexURL(key)) {
                try Task.checkCancellation()
                let blob = try await Self.fingerprintOffActor(legacyURL)
                if blob.digest == indexed.digest {
                    try await publish(legacyURL, key: key, target: target, knownBlob: blob)
                    return
                }
            } else {
                // Cancellation must not collapse into "no checksum": the
                // caller (often a download) would otherwise continue and
                // could report success despite being cancelled.
                let legacyChecksum: ModelFileChecksum?
                do {
                    legacyChecksum = try await legacyDigest(source)
                } catch is CancellationError {
                    throw CancellationError()
                } catch {
                    legacyChecksum = nil
                }
                if let checksum = legacyChecksum {
                    try Task.checkCancellation()
                    do {
                        try await checksum.verify(offActor: legacyURL)
                        let blob = try await Self.fingerprintOffActor(legacyURL)
                        try await publish(legacyURL, key: key, target: target, knownBlob: blob)
                        return
                    } catch ModelDownloadIntegrityError.checksumMismatch {
                        // Different bytes at the legacy path: not this revision.
                    }
                }
            }
        }
        let metadata = try await lock("metadata")
        defer { metadata.unlock() }
        if let blob = try read(Blob.self, at: indexURL(key)),
            hasNonEmptyFile(try blobURL(blob))
        {
            try retain(blob, key: key, target: target)
        }
    }

    private func publish(_ source: URL, key: String, target: URL, knownBlob: Blob? = nil)
        async throws
    {
        // Hash in bounded chunks before taking the metadata lock. Equal-sized but
        // different revisions must never be mistaken for the same model bytes.
        let blob: Blob
        if let knownBlob {
            blob = knownBlob
        } else {
            blob = try await Self.fingerprintOffActor(source)
        }
        try Task.checkCancellation()
        let destination = try blobURL(blob)
        // Fingerprint an existing destination BEFORE the metadata lock:
        // hashing multi-GB blobs under the global lock stalls every other
        // client's publish/remove. The destination is content-addressed
        // by digest, so a concurrent identical publish writes the same
        // bytes and the pre-lock verdict stays valid.
        var existingMatches = false
        if isRegularFile(destination) {
            existingMatches =
                try await Self.fingerprintOffActor(destination).digest == blob.digest
        }
        let metadata = try await lock("metadata")
        defer { metadata.unlock() }
        // The pre-lock verdict can go stale if another client collected
        // the canonical blob in between; a cheap existence recheck under
        // the lock keeps retain() from throwing on a vanished blob.
        if existingMatches && !isRegularFile(destination) {
            existingMatches = false
        }
        if !existingMatches {
            try FileManager.default.createDirectory(
                at: destination.deletingLastPathComponent(), withIntermediateDirectories: true)
            let staging = destination.appendingPathExtension("partial")
            try? FileManager.default.removeItem(at: staging)
            defer { try? FileManager.default.removeItem(at: staging) }
            try FileManager.default.copyItem(at: source, to: staging)
            if FileManager.default.fileExists(atPath: destination.path) {
                _ = try FileManager.default.replaceItemAt(destination, withItemAt: staging)
            } else {
                try FileManager.default.moveItem(at: staging, to: destination)
            }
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
    /// Presence rule matching the manager's: a regular file with content.
    /// An empty placeholder is never a usable model and must not be
    /// reused, recovered, or published as one.
    private func hasNonEmptyFile(_ url: URL) -> Bool {
        guard isRegularFile(url),
            let attributes = try? FileManager.default.attributesOfItem(atPath: url.path),
            (attributes[.size] as? NSNumber)?.int64Value ?? 0 > 0
        else { return false }
        return true
    }

    private func isRegularFile(_ url: URL) -> Bool {
        guard let attributes = try? FileManager.default.attributesOfItem(atPath: url.path),
            attributes[.type] as? FileAttributeType == .typeRegular
        else { return false }
        return true
    }
    private static func relativePath(_ url: URL, in root: URL) -> String? {
        let prefix = root.standardizedFileURL.path + "/"
        guard url.standardizedFileURL.path.hasPrefix(prefix) else { return nil }
        return String(url.standardizedFileURL.path.dropFirst(prefix.count))
    }
    private static func key(_ value: String) -> String {
        SHA256.hash(data: Data(value.utf8)).map { String(format: "%02x", $0) }.joined()
    }

    /// The one Hub metadata lookup, shared with the download paths so host
    /// recognition and digest parsing cannot drift apart.
    static func huggingFaceChecksum(
        _ source: URL, configuration: URLSessionConfiguration = .ephemeral
    ) async throws -> ModelFileChecksum? {
        try await ModelFileMetadata.fromHuggingFace(source, configuration: configuration)?.checksum
    }
    /// Fingerprints without occupying the caller's (usually actor) executor:
    /// multi-gigabyte hashing is seconds of synchronous file IO.
    static func fingerprintOffActor(_ url: URL) async throws -> Blob {
        let task = Task.detached(priority: .utility) { try Self.fingerprint(url) }
        return try await withTaskCancellationHandler {
            try await task.value
        } onCancel: {
            task.cancel()
        }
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
