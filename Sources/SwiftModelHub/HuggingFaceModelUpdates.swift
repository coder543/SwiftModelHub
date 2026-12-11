import Foundation

/// An update means runtime payload bytes changed. Repository commits and
/// documentation changes alone do not make installed weights out of date.
public struct HuggingFaceModelUpdate: Sendable, Equatable {
    public let revision: String
    public let changedFiles: [String]
    public var isAvailable: Bool { !changedFiles.isEmpty }

    public init(revision: String, changedFiles: [String]) {
        self.revision = revision
        self.changedFiles = changedFiles
    }
}

/// Checks installed payloads against one current Hub snapshot. A private local
/// digest cache avoids rereading large unchanged weights on subsequent checks.
/// It never changes weights, pins a model revision, or persists update warnings.
public actor HuggingFaceModelUpdates {
    /// A locally qualified, unpublished bundle may explicitly retain the Hub
    /// payload inventory it supersedes. Do not offer that older payload as an
    /// update; resume normal checking when published runtime files change.
    private struct LocalEvaluation: Decodable {
        let repository: String
        let prefix: String
        let upstreamRuntimeFiles: [String: String]
    }
    private struct Fingerprint: Codable {
        let size: Int
        let modified: Date
        let created: Date
        let digest: String
    }
    private struct Snapshot: Decodable {
        struct File: Decodable {
            struct LFS: Decodable { let sha256: String }
            let rfilename: String
            let size: Int64?
            let blobId: String?
            let lfs: LFS?
        }
        let sha: String
        let siblings: [File]
    }
    private let configuration: URLSessionConfiguration
    private let cacheURL: URL?
    private var fingerprints: [String: Fingerprint]

    public init() {
        configuration = .ephemeral
        cacheURL = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first?
            .appendingPathComponent("SwiftModelHub/content-fingerprints.json")
        fingerprints = cacheURL.flatMap { try? Data(contentsOf: $0) }
            .flatMap { try? JSONDecoder().decode([String: Fingerprint].self, from: $0) } ?? [:]
    }

    init(configuration: URLSessionConfiguration, cacheURL: URL? = nil) {
        self.configuration = configuration
        self.cacheURL = cacheURL
        fingerprints = [:]
    }

    /// `paths` and `roots` are relative to `prefix`, just like the installed
    /// directory. Nil selects every runtime file within that prefix. Callers
    /// downloading one file from a larger repo should supply `paths`.
    public func check(repository: String, directory: URL, prefix: String = "",
                      paths: Set<String>? = nil, roots: Set<String>? = nil,
                      honoringLocalEvaluationReceipt: Bool = true) async throws -> HuggingFaceModelUpdate {
        guard Self.safePath(repository), repository.split(separator: "/").count == 2,
              prefix.isEmpty || (prefix.hasSuffix("/") && Self.safePath(String(prefix.dropLast()))),
              paths?.allSatisfy(Self.safePath) != false, roots?.allSatisfy(Self.safePath) != false else {
            throw ModelAssetError.invalidRepository(repository)
        }
        guard let apiURL = HuggingFaceSnapshot.apiURL(repository: repository, revision: "main") else {
            throw ModelAssetError.invalidRepository(repository)
        }
        let session = URLSession(configuration: configuration)
        defer { session.invalidateAndCancel() }
        var request = URLRequest(url: apiURL, cachePolicy: .reloadIgnoringLocalCacheData)
        request.timeoutInterval = 30
        let (data, response) = try await normalizeCancellationError {
            try await session.data(for: request)
        }
        guard let httpResponse = response as? HTTPURLResponse else {
            throw ModelAssetError.invalidResponse
        }
        guard httpResponse.statusCode == 200 else {
            throw ModelDownloadHTTPResponse.httpError(httpResponse)
        }
        let snapshot = try JSONDecoder().decode(Snapshot.self, from: data)
        guard ModelFileChecksum.validHex(snapshot.sha, length: 40) else { throw ModelAssetError.invalidResponse }
        var seen = Set<String>(), changed: [String] = []
        var remoteFiles: [String: String] = [:]
        for file in snapshot.siblings where file.rfilename.hasPrefix(prefix) {
            let path = String(file.rfilename.dropFirst(prefix.count))
            guard Self.isRuntimeFile(path), paths?.contains(path) != false,
                  roots.map({ roots in roots.contains { path == $0 || path.hasPrefix($0 + "/") } }) != false else { continue }
            guard Self.safePath(path), seen.insert(path).inserted, let size = file.size, size >= 0 else {
                throw ModelAssetError.invalidResponse
            }
            let checksum: ModelFileChecksum
            if let sha = file.lfs?.sha256 { checksum = try ModelFileChecksum(sha256: sha) }
            else if let sha = file.blobId, ModelFileChecksum.validHex(sha, length: 40) {
                checksum = .gitBlobSHA1(sha.lowercased())
            } else { throw ModelDownloadIntegrityError.missingChecksum }
            remoteFiles[path] = "\(size):\(checksum.digest)"
            let local = directory.appendingPathComponent(path)
            let key = local.standardizedFileURL.path
            let values = try? local.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey, .contentModificationDateKey, .creationDateKey])
            guard values?.isRegularFile == true, let bytes = values?.fileSize, Int64(bytes) == size,
                  let modified = values?.contentModificationDate, let created = values?.creationDate else {
                changed.append(path); fingerprints[key] = nil; continue
            }
            let expected = checksum.digest
            if let cached = fingerprints[key], cached.size == bytes, cached.modified == modified,
               cached.created == created, cached.digest.count == expected.count {
                if cached.digest != expected { changed.append(path) }
                continue
            }
            do {
                try await checksum.verify(offActor: local)
                fingerprints[key] = Fingerprint(size: bytes, modified: modified, created: created, digest: expected)
            } catch is CancellationError { throw CancellationError() }
            catch ModelDownloadIntegrityError.checksumMismatch(_, _, let actual) {
                changed.append(path)
                fingerprints[key] = Fingerprint(size: bytes, modified: modified, created: created, digest: actual)
            }
        }
        guard !seen.isEmpty || paths?.isEmpty == false else { throw ModelAssetError.invalidResponse }
        // An explicitly selected file disappearing is meaningful too.
        if let paths {
            changed += paths.filter { Self.isRuntimeFile($0) && !seen.contains($0) }
        }
        try Task.checkCancellation()
        if let cacheURL {
            // Digest memoization is optional; failure cannot turn an update into
            // a download failure or alter the installed model.
            try? FileManager.default.createDirectory(at: cacheURL.deletingLastPathComponent(), withIntermediateDirectories: true)
            try? JSONEncoder().encode(fingerprints).write(to: cacheURL, options: .atomic)
        }
        if honoringLocalEvaluationReceipt,
           let data = try? Data(contentsOf: directory.appendingPathComponent(".hf-local-evaluation.json")),
           let local = try? JSONDecoder().decode(LocalEvaluation.self, from: data),
           local.repository == repository, local.prefix == prefix,
           local.upstreamRuntimeFiles == remoteFiles {
            changed = []
        }
        return HuggingFaceModelUpdate(revision: snapshot.sha, changedFiles: changed.sorted())
    }

    public static func isRuntimeFile(_ path: String) -> Bool {
        let name = path.split(separator: "/").last?.lowercased() ?? ""
        return !name.hasPrefix(".") && !name.hasSuffix(".md") && !name.hasSuffix(".markdown")
            && !["license", "license.txt", "license-apache", "notice", "notice.txt", "sha256sums"].contains(name)
    }

    private static func safePath(_ path: String) -> Bool {
        !path.isEmpty && !path.contains("\\") && !path.contains(":") && !path.contains("%")
            && !path.unicodeScalars.contains(where: { $0.properties.generalCategory == .control })
            && path.split(separator: "/", omittingEmptySubsequences: false)
                .allSatisfy { !$0.isEmpty && $0 != "." && $0 != ".." }
    }
}
