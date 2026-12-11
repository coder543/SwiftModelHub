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
    public let expectedFileSizeBytes: Int64?
    public let expectedProjectorFileSizeBytes: Int64?
    public let additionalShards: [ModelAssetShard]
    public let speculativeDrafter: LanguageModelDrafterAsset?
    public let multimodalProjector: LanguageModelProjectorAsset?
    public let detail: String
    public let isCustom: Bool
    public var isDownloadable: Bool { !downloadURL.isFileURL }
    public var enabledSpeculativeDrafter: LanguageModelDrafterAsset? {
        speculativeDrafter?.isEnabledByDefault == true ? speculativeDrafter : nil
    }
    public init(
        id: String, displayName: String, quantization: String, fileName: String,
        downloadURL: URL, expectedFileSizeBytes: Int64? = nil,
        expectedProjectorFileSizeBytes: Int64? = nil,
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
        self.expectedFileSizeBytes = expectedFileSizeBytes
        self.expectedProjectorFileSizeBytes = expectedProjectorFileSizeBytes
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
    public let expectedFileSizeBytes: Int64

    public init(downloadURL: URL, expectedFileSizeBytes: Int64) {
        self.downloadURL = downloadURL
        self.expectedFileSizeBytes = expectedFileSizeBytes
    }
}

public struct ModelDownloadStatus: Identifiable, Equatable, Sendable {
    public enum State: Equatable, Sendable {
        case missing
        case needsUpdate(URL)
        case cached(URL)
    }
    public let model: ModelAsset
    public var state: State
    public var multimodalProjectorURL: URL?
    public var speculativeDrafterURL: URL?
    public var id: String { model.id }
    public var isReady: Bool { if case .cached = state { true } else { false } }
}

public nonisolated struct LanguageModelDrafterAsset: Hashable, Codable, Sendable {
    public let type: LanguageModelDrafterType
    public let fileName: String
    public let downloadURL: URL
    public let expectedFileSizeBytes: Int64?
    public let isEnabledByDefault: Bool

    public init(
        type: LanguageModelDrafterType,
        fileName: String,
        downloadURL: URL,
        expectedFileSizeBytes: Int64? = nil,
        isEnabledByDefault: Bool = true
    ) {
        self.type = type
        self.fileName = fileName
        self.downloadURL = downloadURL
        self.expectedFileSizeBytes = expectedFileSizeBytes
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

    public var summary: String {
        let percent = fraction.formatted(.percent.precision(.fractionLength(0)))
        guard totalBytes > 0 else {
            return percent
        }

        let written = ByteCountFormatter.string(fromByteCount: bytesWritten, countStyle: .file)
        let total = ByteCountFormatter.string(fromByteCount: totalBytes, countStyle: .file)
        return "\(percent) · \(written) of \(total)"
    }

    public init(bytesWritten: Int64, totalBytes: Int64) {
        self.bytesWritten = bytesWritten
        self.totalBytes = totalBytes
    }
}

public nonisolated struct HuggingFaceGGUFSource {
    public let repositoryID: String
    public let repositoryPathComponents: [String]
    public let filePathComponents: [String]
    public let url: URL

    public init?(url: URL) {
        guard url.pathExtension.lowercased() == "gguf",
            let host = url.host?.lowercased(),
            host == "huggingface.co" || host.hasSuffix(".huggingface.co")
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

    public init(
        repositoryID: String, repositoryPathComponents: [String], filePathComponents: [String],
        url: URL
    ) {
        self.repositoryID = repositoryID
        self.repositoryPathComponents = repositoryPathComponents
        self.filePathComponents = filePathComponents
        self.url = url
    }
}
