import Foundation

public nonisolated enum LanguageModelDrafterType: String, Hashable, Codable, Sendable {
    case mtp
    case dspark
    case dflash
}

public struct ModelAsset: Identifiable, Hashable, Sendable {
    public let id: String
    public let displayName: String
    public let quantization: String
    public let fileName: String
    public let downloadURL: URL
    /// Whether the multimodal projector must be present for this model to
    /// report complete. An optional projector may be absent remotely or
    /// locally without blocking use of the model itself. This replaces the
    /// former size-based signalling: sizes are never a correctness input.
    public let projectorIsRequired: Bool
    public let additionalShards: [ModelAssetShard]
    public let speculativeDrafter: LanguageModelDrafterAsset?
    public let multimodalProjector: LanguageModelProjectorAsset?
    public let detail: String
    public let isCustom: Bool
    /// True when the model file lives at a remote URL rather than a local
    /// file URL. Local models are adopted through shared-storage migration
    /// when status is queried; `downloadLanguageModel` is a no-op for them.
    public var isRemote: Bool { !downloadURL.isFileURL }
    /// The speculative drafter the hub downloads by default, i.e. the one
    /// whose catalog entry opts in. A drafter with
    /// `isEnabledByDefault == false` is never fetched by
    /// `downloadLanguageModel` — enabling it is the caller's decision and
    /// must be expressed by cataloguing the model with it enabled.
    public var defaultEnabledSpeculativeDrafter: LanguageModelDrafterAsset? {
        speculativeDrafter?.isEnabledByDefault == true ? speculativeDrafter : nil
    }
    public init(
        id: String, displayName: String, quantization: String, fileName: String,
        downloadURL: URL, projectorIsRequired: Bool = false,
        additionalShards: [ModelAssetShard] = [],
        speculativeDrafter: LanguageModelDrafterAsset? = nil,
        multimodalProjector: LanguageModelProjectorAsset? = nil,
        detail: String = "", isCustom: Bool = false
    ) {
        self.id = id
        self.displayName = displayName
        self.quantization = quantization
        self.fileName = fileName
        self.downloadURL = downloadURL
        self.projectorIsRequired = projectorIsRequired
        self.additionalShards = additionalShards
        self.speculativeDrafter = speculativeDrafter
        self.multimodalProjector = multimodalProjector
        self.detail = detail
        self.isCustom = isCustom
    }
    public static func displayName(fromGGUFFileName fileName: String) -> String {
        let stem = ggufStem(from: fileName)
        guard let quantization = quantizationSuffix(in: stem) else {
            return normalizedGGUFDisplayName(stem)
        }
        let suffix = "-\(quantization)"
        guard stem.hasSuffix(suffix) else {
            return normalizedGGUFDisplayName(stem)
        }
        let displayName = String(stem.dropLast(suffix.count))
        return normalizedGGUFDisplayName(displayName.isEmpty ? stem : displayName)
    }

    public static func inferredQuantization(fromGGUFFileName fileName: String) -> String {
        let stem = ggufStem(from: fileName)
        return quantizationSuffix(in: stem) ?? "GGUF"
    }

    private static func ggufStem(from fileName: String) -> String {
        guard fileName.lowercased().hasSuffix(".gguf") else {
            return fileName
        }
        return String(fileName.dropLast(5))
    }

    private static func quantizationSuffix(in stem: String) -> String? {
        let parts = stem.split(separator: "-").map(String.init)
        for startIndex in parts.indices {
            let candidate = parts[startIndex...].joined(separator: "-")
            if candidate.range(of: #"^(UD-)?[IQ][0-9](_[A-Z0-9]+)+$"#, options: .regularExpression)
                != nil
            {
                return candidate
            }
        }
        return nil
    }

    private static func normalizedGGUFDisplayName(_ stem: String) -> String {
        let separated =
            stem
            .replacingOccurrences(of: "-", with: " ")
            .replacingOccurrences(of: "_", with: " ")
        return separated.split(whereSeparator: \.isWhitespace).map { word in
            guard let first = word.first else {
                return ""
            }
            return first.uppercased() + word.dropFirst()
        }.joined(separator: " ")
    }

}

public nonisolated struct ModelAssetShard: Hashable, Codable, Sendable {
    public let downloadURL: URL

    public init(downloadURL: URL) {
        self.downloadURL = downloadURL
    }
}

/// Presence status for a model file and its required companions.
///
/// `complete` means every required file *exists* — it does not mean the
/// bytes were verified. Integrity is established by
/// `HuggingFaceModelAssetManager.downloadLanguageModel` (verified before
/// publication and before reuse) or by an explicit
/// `HuggingFaceModelAssetManager.verify(_:)` call. Apps that load files
/// they did not download through the hub in this process should verify
/// before trusting them.
public struct ModelDownloadStatus: Identifiable, Equatable, Sendable {
    public enum State: Equatable, Sendable {
        case missing
        /// The main file exists but a required companion (shard, default
        /// drafter, or required projector) is not present.
        case incomplete(URL)
        /// The main file and every required companion are present.
        case complete(URL)
    }
    public let model: ModelAsset
    public let state: State
    public let multimodalProjectorURL: URL?
    public let speculativeDrafterURL: URL?
    public var id: String { model.id }
    /// True when `state` is `.complete`: all required files are present.
    /// This is a presence statement, not an integrity guarantee; see the
    /// type documentation.
    public var isComplete: Bool { if case .complete = state { true } else { false } }

    public init(
        model: ModelAsset, state: State, multimodalProjectorURL: URL? = nil,
        speculativeDrafterURL: URL? = nil
    ) {
        self.model = model
        self.state = state
        self.multimodalProjectorURL = multimodalProjectorURL
        self.speculativeDrafterURL = speculativeDrafterURL
    }
}

public nonisolated struct LanguageModelDrafterAsset: Hashable, Codable, Sendable {
    public let type: LanguageModelDrafterType
    public let fileName: String
    public let downloadURL: URL
    public let isEnabledByDefault: Bool

    public init(
        type: LanguageModelDrafterType,
        fileName: String,
        downloadURL: URL,
        isEnabledByDefault: Bool = true
    ) {
        self.type = type
        self.fileName = fileName
        self.downloadURL = downloadURL
        self.isEnabledByDefault = isEnabledByDefault
    }
}
public nonisolated struct LanguageModelProjectorAsset: Hashable, Codable, Sendable {
    public static let defaultFileName = "mmproj-F16.gguf"

    public let repositoryID: String
    public let fileName: String
    public let downloadURL: URL

    public var storageDirectoryName: String {
        Self.storageDirectoryName(forRepositoryID: repositoryID)
    }

    public static func defaultHuggingFaceProjector(for modelURL: URL)
        -> LanguageModelProjectorAsset?
    {
        guard let source = HuggingFaceGGUFSource(url: modelURL) else {
            return nil
        }
        return LanguageModelProjectorAsset(
            repositoryID: source.repositoryID,
            fileName: Self.defaultFileName,
            downloadURL: source.urlByReplacingFileName(with: Self.defaultFileName)
        )
    }

    private static func storageDirectoryName(forRepositoryID repositoryID: String) -> String {
        let allowed = CharacterSet.alphanumerics.union(CharacterSet(charactersIn: ".-_"))
        let scalars = repositoryID.unicodeScalars.map { scalar in
            allowed.contains(scalar) ? String(scalar) : "_"
        }
        let sanitized = scalars.joined()
        return sanitized.isEmpty ? "huggingface" : sanitized
    }

    public init(repositoryID: String, fileName: String, downloadURL: URL) {
        self.repositoryID = repositoryID
        self.fileName = fileName
        self.downloadURL = downloadURL
    }
}

public nonisolated struct ModelDownloadProgress: Equatable, Sendable {
    public let bytesWritten: Int64
    public let totalBytes: Int64

    public var fraction: Double {
        guard totalBytes > 0 else {
            return 0
        }
        return min(max(Double(bytesWritten) / Double(totalBytes), 0), 1)
    }

    public init(bytesWritten: Int64, totalBytes: Int64) {
        self.bytesWritten = bytesWritten
        self.totalBytes = totalBytes
    }
}

/// How a caller-requested file download establishes integrity.
///
/// The hub never accepts caller-provided sizes or checksums. Verification
/// material always comes from Hugging Face Hub metadata for the URL being
/// downloaded, or nowhere — in which case the caller must have said so
/// explicitly with `allowUnverified`.
public nonisolated enum ModelDownloadVerificationPolicy: Sendable, Equatable {
    /// Hugging Face URLs must resolve a checksum from Hub metadata
    /// (fail-closed); any other URL raises
    /// `ModelAssetError.verificationRequired` because no digest source
    /// exists for it.
    case hubMetadataRequired
    /// Download and reuse bytes with no integrity guarantee. Only for
    /// mirrors, local servers, and other non-Hub origins whose bytes the
    /// caller trusts by other means. This policy never applies to Hub-host
    /// URLs: those always fail closed when no digest can be obtained.
    case allowUnverified
}

public nonisolated struct HuggingFaceGGUFSource {
    public let repositoryID: String
    public let repositoryPathComponents: [String]
    public let filePathComponents: [String]
    public let url: URL

    public init?(url: URL) {
        guard url.pathExtension.lowercased() == "gguf",
            let host = url.host?.lowercased(),
            host == "huggingface.co" || host == "hf.co" || host.hasSuffix(".huggingface.co")
        else {
            return nil
        }

        let components = url.pathComponents
        guard let resolveIndex = components.firstIndex(of: "resolve"),
            resolveIndex > 1,
            components.count > resolveIndex + 2
        else {
            return nil
        }

        repositoryID = components[1..<resolveIndex].joined(separator: "/")
        repositoryPathComponents = Array(components[1..<resolveIndex])
        filePathComponents = Array(components[(resolveIndex + 2)...])
        self.url = url
    }

    public func urlByReplacingFileName(with fileName: String) -> URL {
        url.deletingLastPathComponent().appendingPathComponent(fileName)
    }

    init(
        repositoryID: String, repositoryPathComponents: [String], filePathComponents: [String],
        url: URL
    ) {
        self.repositoryID = repositoryID
        self.repositoryPathComponents = repositoryPathComponents
        self.filePathComponents = filePathComponents
        self.url = url
    }
}
