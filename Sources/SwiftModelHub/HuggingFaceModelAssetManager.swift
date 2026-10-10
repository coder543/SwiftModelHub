import Foundation

public actor HuggingFaceModelAssetManager {
    private let catalog: [ModelAsset]
    private let applicationSupportDirectory: URL
    private let sharedStorage: SharedModelStorage?
    private let checksumResolver: @Sendable (URL) async throws -> ModelFileChecksum?
    private var activeDownloads: [String: Task<Void, Error>] = [:]
    private var activeFileTargets: Set<URL> = []
    private let requestPool = DownloadRequestPool(limit: 10)

    public init(
        catalog: [ModelAsset] = [],
        applicationSupportDirectory: URL,
        sharedStorage: SharedModelStorage? = nil
    ) {
        self.init(
            catalog: catalog, applicationSupportDirectory: applicationSupportDirectory,
            sharedStorage: sharedStorage,
            checksumResolver: { try await ModelFileChecksum.fromHuggingFace($0) })
    }

    init(
        catalog: [ModelAsset] = [], applicationSupportDirectory: URL,
        sharedStorage: SharedModelStorage? = nil,
        checksumResolver: @escaping @Sendable (URL) async throws -> ModelFileChecksum?
    ) {
        self.catalog = catalog
        self.applicationSupportDirectory = applicationSupportDirectory
        self.sharedStorage = sharedStorage
        self.checksumResolver = checksumResolver
    }

    public func statuses() async -> [ModelDownloadStatus] {
        await statuses(for: catalog)
    }

    public func statuses(for models: [ModelAsset]) async -> [ModelDownloadStatus] {
        var result: [ModelDownloadStatus] = []
        for model in models { result.append(await status(for: model)) }
        return result
    }

    public func discoveredLocalModels(excluding knownModels: [ModelAsset]) async -> [ModelAsset] {
        if sharedStorage?.isAvailable == true {
            for model in knownModels { try? await prepareSharedModel(model) }
            let legacy = applicationSupportDirectory.appendingPathComponent("Models")
            let knownLegacyPaths = Set(
                knownModels.map { legacyModelURL(for: $0).standardizedFileURL.path })
            if let files = FileManager.default.enumerator(
                at: legacy, includingPropertiesForKeys: [.isRegularFileKey],
                options: [.skipsHiddenFiles])
            {
                let urls = files.compactMap { $0 as? URL }
                for url in urls
                where url.pathExtension.lowercased() == "gguf"
                    && Self.isSelectableGGUFFileName(url.lastPathComponent)
                    && !knownLegacyPaths.contains(url.standardizedFileURL.path)
                {
                    try? await prepareSharedModel(discoveredLocalModel(for: url))
                }
            }
        }
        let knownPaths = Set(knownModels.map { localModelURL(for: $0).standardizedFileURL.path })
        guard
            let urls = FileManager.default.enumerator(
                at: modelsDirectory,
                includingPropertiesForKeys: [.isRegularFileKey],
                options: [.skipsHiddenFiles]
            )
        else {
            return []
        }

        let discovered =
            urls.compactMap { $0 as? URL }
            .filter { url in
                guard url.pathExtension.lowercased() == "gguf",
                    Self.isSelectableGGUFFileName(url.lastPathComponent),
                    !knownPaths.contains(url.standardizedFileURL.path),
                    !isMultimodalProjectorURL(url)
                else {
                    return false
                }
                let values = try? url.resourceValues(forKeys: [.isRegularFileKey])
                return values?.isRegularFile != false
            }
            .sorted {
                $0.lastPathComponent.localizedStandardCompare($1.lastPathComponent)
                    == .orderedAscending
            }
            .map(discoveredLocalModel)
        // Files copied directly into this client's shared Models directory also
        // need an ownership reference so explicit deletion can release them.
        for model in discovered { try? await prepareSharedModel(model) }
        return discovered
    }

    public func status(for model: ModelAsset) async -> ModelDownloadStatus {
        try? await prepareSharedModel(model)
        let url = localModelURL(for: model)
        let drafterURL = cachedSpeculativeDrafterURL(for: model)
        let hasRequiredDrafter = model.enabledSpeculativeDrafter == nil || drafterURL != nil
        if complete(url, expectedSize: model.expectedFileSizeBytes) {
            try? markExcludedFromBackup(url.deletingLastPathComponent())
            try? markExcludedFromBackup(url)
            return ModelDownloadStatus(
                model: model,
                state: hasRequiredDrafter ? .cached(url) : .needsUpdate(url),
                multimodalProjectorURL: cachedMultimodalProjectorURL(for: model),
                speculativeDrafterURL: drafterURL
            )
        }
        return ModelDownloadStatus(model: model, state: .missing)
    }

    public func downloadLanguageModel(
        _ model: ModelAsset,
        progress: @escaping @MainActor (ModelDownloadProgress) -> Void
    ) async throws {
        guard activeDownloads[model.id] == nil else {
            throw ModelAssetError.badResponse
        }
        // Register the whole operation before its first suspension, including all
        // HEAD probes and transitions between model, drafter, and projector files.
        let download = Task {
            try await performLanguageModelDownload(model, progress: progress)
        }
        activeDownloads[model.id] = download
        defer { activeDownloads[model.id] = nil }
        do {
            try await withTaskCancellationHandler {
                try await download.value
            } onCancel: {
                download.cancel()
            }
        } catch {
            if download.isCancelled || error is CancellationError
                || (error as? URLError)?.code == .cancelled
            {
                throw ModelAssetError.cancelled
            }
            throw error
        }
    }

    /// Downloads an arbitrary model asset using the same parallel range transport as GGUF files.
    /// Hugging Face files are verified against the Hub's SHA-256 (LFS) or Git blob
    /// SHA-1. Supply expectedSHA256 for a publisher manifest or a non-Hub URL.
    /// Existing files are verified before reuse; failed downloads preserve the destination.
    public func downloadFile(
        from url: URL,
        to destination: URL,
        expectedFileSizeBytes: Int64? = nil,
        expectedSHA256: String? = nil,
        progress: @escaping @MainActor (ModelDownloadProgress) -> Void
    ) async throws {
        try Task.checkCancellation()
        let target = destination.standardizedFileURL
        guard activeFileTargets.insert(target).inserted else { throw ModelAssetError.badResponse }
        defer { activeFileTargets.remove(target) }
        let checksum: ModelFileChecksum?
        if let expectedSHA256 {
            checksum = try ModelFileChecksum(sha256: expectedSHA256)
        } else {
            checksum = try await checksumResolver(url)
        }
        try await downloadFile(
            from: url, to: destination, expectedFileSizeBytes: expectedFileSizeBytes,
            checksum: checksum, registered: true, progress: progress)
    }

    private func downloadFile(
        from url: URL, to destination: URL, expectedFileSizeBytes: Int64?,
        checksum: ModelFileChecksum?, registered: Bool = false,
        progress: @escaping @MainActor (ModelDownloadProgress) -> Void
    ) async throws {
        try Task.checkCancellation()
        let target = destination.standardizedFileURL
        if !registered {
            guard activeFileTargets.insert(target).inserted else {
                throw ModelAssetError.badResponse
            }
        }
        defer { if !registered { activeFileTargets.remove(target) } }
        if let expected = expectedFileSizeBytes {
            guard expected >= 0 else { throw ModelAssetError.badResponse }
            let values = try? target.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey])
            if values?.isRegularFile == true, values?.fileSize == Int(exactly: expected) {
                if try matchesChecksum(target, checksum: checksum) {
                    await progress(
                        ModelDownloadProgress(bytesWritten: expected, totalBytes: expected))
                    return
                }
            }
        }
        let parent = target.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: parent, withIntermediateDirectories: true)
        try markExcludedFromBackup(parent)
        let staging = parent.appendingPathComponent(".download-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: staging) }
        try await downloadRequiredFile(from: url, to: staging, progress: progress)
        try Task.checkCancellation()
        if let expected = expectedFileSizeBytes {
            let size = try staging.resourceValues(forKeys: [.fileSizeKey]).fileSize
            guard size == Int(exactly: expected) else { throw ModelAssetError.fileSizeMismatch }
        }
        try checksum?.verify(staging, displayName: target.lastPathComponent)
        try Task.checkCancellation()
        if FileManager.default.fileExists(atPath: target.path) {
            _ = try FileManager.default.replaceItemAt(target, withItemAt: staging)
        } else {
            try FileManager.default.moveItem(at: staging, to: target)
        }
    }

    private func performLanguageModelDownload(
        _ model: ModelAsset,
        progress: @escaping @MainActor (ModelDownloadProgress) -> Void
    ) async throws {
        try Task.checkCancellation()
        guard model.isDownloadable else {
            return
        }
        if let sharedStorage, !sharedStorage.isAvailable {
            throw SharedModelStorageError.unavailable
        }
        try await prepareSharedModel(model, restore: true)

        let target = localModelURL(for: model)
        let modelChecksum = try await checksumResolver(model.downloadURL)
        let modelExists = try verified(
            target, expectedSize: model.expectedFileSizeBytes, checksum: modelChecksum)
        let drafter = model.enabledSpeculativeDrafter
        let drafterTarget = drafter.map(localSpeculativeDrafterURL)
        let drafterChecksum: ModelFileChecksum?
        if let drafter {
            drafterChecksum = try await checksumResolver(drafter.downloadURL)
        } else {
            drafterChecksum = nil
        }
        let drafterExists =
            try drafterTarget.map {
                try verified(
                    $0, expectedSize: drafter?.expectedFileSizeBytes, checksum: drafterChecksum)
            }
            ?? false
        let projector = model.multimodalProjector
        let projectorTarget = projector.map(localMultimodalProjectorURL)
        var projectorExists =
            projectorTarget.map { complete($0, expectedSize: model.expectedProjectorFileSizeBytes) }
            ?? false
        let projectorRemoteInfo: RemoteFileInfo?
        if let projector, !projectorExists {
            projectorRemoteInfo = try await remoteFileInfoIfAvailable(at: projector.downloadURL)
            if model.expectedProjectorFileSizeBytes != nil, projectorRemoteInfo == nil {
                throw ModelAssetError.badResponse
            }
        } else {
            projectorRemoteInfo = nil
        }
        let projectorRemoteSize = projectorRemoteInfo?.size
        let projectorAvailable = projectorExists || projectorRemoteInfo != nil
        let projectorChecksum: ModelFileChecksum?
        if let projector, projectorAvailable {
            projectorChecksum = try await checksumResolver(projector.downloadURL)
            if let projectorTarget {
                projectorExists = try verified(
                    projectorTarget, expectedSize: model.expectedProjectorFileSizeBytes,
                    checksum: projectorChecksum)
            }
        } else {
            projectorChecksum = nil
        }
        let shouldDownloadProjector =
            projector != nil && !projectorExists && projectorAvailable
        let cachedProjectorSize = projectorTarget.map(fileSize) ?? 0

        let aggregator = await ModelDownloadProgressAggregator(
            modelBytes: modelExists ? fileSize(at: target) : 0,
            modelTotalBytes: modelExists ? fileSize(at: target) : model.expectedFileSizeBytes,
            projectorBytes: projectorExists ? cachedProjectorSize : 0,
            projectorTotalBytes: projectorExists
                ? cachedProjectorSize
                : projectorRemoteSize ?? model.expectedProjectorFileSizeBytes,
            includesProjector: projectorExists || shouldDownloadProjector,
            drafterBytes: drafterExists ? drafterTarget.map(fileSize) ?? 0 : 0,
            drafterTotalBytes: drafterExists
                ? drafterTarget.map(fileSize)
                : drafter?.expectedFileSizeBytes,
            includesDrafter: drafter != nil,
            progress: progress
        )
        await aggregator.emitCurrent()

        if modelExists {
            try? markExcludedFromBackup(target.deletingLastPathComponent())
            try? markExcludedFromBackup(target)
            await aggregator.finishModel(bytes: fileSize(at: target))
        } else {
            try FileManager.default.createDirectory(
                at: target.deletingLastPathComponent(), withIntermediateDirectories: true)
            try markExcludedFromBackup(target.deletingLastPathComponent())

            try await downloadManagedFile(
                from: model.downloadURL,
                to: target,
                legacyURL: legacyModelURL(for: model),
                expectedSize: model.expectedFileSizeBytes,
                checksum: modelChecksum,
                progress: { update in
                    aggregator.updateModel(update)
                }
            )
            await aggregator.finishModel(bytes: fileSize(at: target))
        }

        if let drafter, !drafterExists {
            try await downloadSpeculativeDrafter(
                drafter, for: model, checksum: drafterChecksum, progress: aggregator)
        }

        if let projector, shouldDownloadProjector {
            try await downloadMultimodalProjector(
                projector,
                for: model,
                checksum: projectorChecksum,
                progress: aggregator
            )
        }
        await aggregator.emitCurrent()
    }

    public func cancelLanguageModelDownload(_ model: ModelAsset) {
        guard model.isDownloadable else {
            return
        }
        activeDownloads[model.id]?.cancel()
    }

    public func deleteLanguageModel(
        _ model: ModelAsset,
        preservingProjectorsFor knownModels: [ModelAsset] = []
    ) async throws {
        // Explicit deletion also applies to locally discovered files.
        let target = localModelURL(for: model)
        if FileManager.default.fileExists(atPath: target.path) {
            try await removeManagedFile(target)
        }
        if let drafter = model.speculativeDrafter {
            let drafterTarget = localSpeculativeDrafterURL(for: drafter)
            if FileManager.default.fileExists(atPath: drafterTarget.path) {
                try await removeManagedFile(drafterTarget)
            }
        }

        let remainingModels = knownModels.filter { $0.id != model.id }
        try await removeOrphanedMultimodalProjectors(preserving: remainingModels)
    }

    public func localModelURL(for model: ModelAsset) -> URL {
        let legacy = legacyModelURL(for: model)
        return sharedStorage?.localURL(
            source: model.downloadURL, legacyURL: legacy,
            legacyDirectory: applicationSupportDirectory) ?? legacy
    }

    private func legacyModelURL(for model: ModelAsset) -> URL {
        if model.downloadURL.isFileURL {
            return model.downloadURL
        }
        if let source = HuggingFaceGGUFSource(url: model.downloadURL) {
            return Self.appendingHuggingFaceStoragePath(
                source.repositoryPathComponents + source.filePathComponents,
                to: applicationSupportDirectory.appendingPathComponent("Models")
            )
        }
        return applicationSupportDirectory.appendingPathComponent("Models/\(model.fileName)")
    }

    public func localMultimodalProjectorURL(for projector: LanguageModelProjectorAsset) -> URL {
        let legacy = legacyProjectorURL(for: projector)
        return sharedStorage?.localURL(
            source: projector.downloadURL, legacyURL: legacy,
            legacyDirectory: applicationSupportDirectory, projector: true) ?? legacy
    }

    private func legacyProjectorURL(for projector: LanguageModelProjectorAsset) -> URL {
        applicationSupportDirectory.appendingPathComponent("Models/MultimodalProjectors")
            .appendingPathComponent(projector.storageDirectoryName, isDirectory: true)
            .appendingPathComponent(projector.fileName)
    }

    public func localSpeculativeDrafterURL(for drafter: LanguageModelDrafterAsset) -> URL {
        let legacy = legacyDrafterURL(for: drafter)
        return sharedStorage?.localURL(
            source: drafter.downloadURL, legacyURL: legacy,
            legacyDirectory: applicationSupportDirectory) ?? legacy
    }

    private func legacyDrafterURL(for drafter: LanguageModelDrafterAsset) -> URL {
        if let source = HuggingFaceGGUFSource(url: drafter.downloadURL) {
            return Self.appendingHuggingFaceStoragePath(
                source.repositoryPathComponents + source.filePathComponents,
                to: applicationSupportDirectory.appendingPathComponent("Models")
            )
        }
        return applicationSupportDirectory.appendingPathComponent("Models/\(drafter.fileName)")
    }

    public func removeOrphanedMultimodalProjectors(preserving models: [ModelAsset]) async throws {
        let activeStorageNames = Set(
            models.compactMap { model -> String? in
                guard let projector = model.multimodalProjector,
                    FileManager.default.fileExists(atPath: localModelURL(for: model).path)
                else {
                    return nil
                }
                return localMultimodalProjectorURL(for: projector).deletingLastPathComponent()
                    .lastPathComponent
            })

        guard
            let projectorDirectories = try? FileManager.default.contentsOfDirectory(
                at: projectorsDirectory,
                includingPropertiesForKeys: [.isDirectoryKey],
                options: [.skipsHiddenFiles]
            )
        else {
            return
        }

        for url in projectorDirectories where !activeStorageNames.contains(url.lastPathComponent) {
            let values = try? url.resourceValues(forKeys: [.isDirectoryKey])
            if values?.isDirectory != false {
                if sharedStorage != nil,
                    let files = FileManager.default.enumerator(
                        at: url, includingPropertiesForKeys: [.isRegularFileKey])
                {
                    let candidates = files.compactMap { $0 as? URL }.filter {
                        (try? $0.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true
                    }
                    for file in candidates { try await removeManagedFile(file) }
                }
                try FileManager.default.removeItem(at: url)
            }
        }
    }

    private static func isSelectableGGUFFileName(_ fileName: String) -> Bool {
        let lowercased = fileName.lowercased()
        return !lowercased.contains("mmproj")
            && !lowercased.contains("imatrix")
            && !lowercased.hasPrefix("mtp-")
            && !lowercased.contains("-mtp.")
            && !lowercased.contains("draft")
            && !lowercased.contains("dspark")
    }

    private var modelsDirectory: URL {
        (sharedStorage?.directory(fallback: applicationSupportDirectory)
            ?? applicationSupportDirectory)
            .appendingPathComponent("Models", isDirectory: true)
    }

    private var projectorsDirectory: URL {
        modelsDirectory
            .appendingPathComponent("MultimodalProjectors", isDirectory: true)
    }

    private static func appendingHuggingFaceStoragePath(_ components: [String], to root: URL) -> URL
    {
        components.reduce(root) { url, component in
            url.appendingPathComponent(sanitizedPathComponent(component))
        }
    }

    private static func sanitizedPathComponent(_ component: String) -> String {
        let trimmed = component.trimmingCharacters(in: .whitespacesAndNewlines)
        let allowed = CharacterSet.alphanumerics.union(CharacterSet(charactersIn: ".-_"))
        let sanitized = trimmed.unicodeScalars.map { scalar in
            allowed.contains(scalar) ? String(scalar) : "-"
        }.joined()
        return sanitized.isEmpty || sanitized == "." || sanitized == ".." ? "-" : sanitized
    }

    private func isMultimodalProjectorURL(_ url: URL) -> Bool {
        let projectorPath = projectorsDirectory.standardizedFileURL.path
        return url.standardizedFileURL.path.hasPrefix(projectorPath + "/")
    }

    private func discoveredLocalModel(for url: URL) -> ModelAsset {
        let fileName = url.lastPathComponent
        return ModelAsset(
            id: "local_gguf_\(localModelIdentifier(for: url))",
            displayName: ModelAsset.displayName(fromGGUFFileName: fileName),
            quantization: ModelAsset.inferredQuantization(fromGGUFFileName: fileName),
            fileName: fileName,
            downloadURL: url,
            detail: "",
            isCustom: true
        )
    }

    private func localModelIdentifier(for url: URL) -> String {
        let relativePath = url.standardizedFileURL.path
            .replacingOccurrences(of: modelsDirectory.standardizedFileURL.path + "/", with: "")
        return relativePath.replacingOccurrences(of: "/", with: "_")
    }

    private func fileSize(at url: URL) -> Int64 {
        guard let values = try? url.resourceValues(forKeys: [.fileSizeKey]),
            let size = values.fileSize
        else {
            return 0
        }
        return Int64(size)
    }

    private func complete(_ url: URL, expectedSize: Int64?) -> Bool {
        guard let values = try? url.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey]),
            values.isRegularFile == true, let size = values.fileSize, size > 0
        else { return false }
        return expectedSize.map { $0 == Int64(size) } ?? true
    }

    private func matchesChecksum(_ url: URL, checksum: ModelFileChecksum?) throws -> Bool {
        do {
            try checksum?.verify(url)
            return true
        } catch ModelDownloadIntegrityError.checksumMismatch { return false }
    }

    private func verified(_ url: URL, expectedSize: Int64?, checksum: ModelFileChecksum?) throws
        -> Bool
    {
        try complete(url, expectedSize: expectedSize) && matchesChecksum(url, checksum: checksum)
    }

    private func cachedMultimodalProjectorURL(for model: ModelAsset) -> URL? {
        guard let projector = model.multimodalProjector else {
            return nil
        }
        let url = localMultimodalProjectorURL(for: projector)
        return complete(url, expectedSize: model.expectedProjectorFileSizeBytes) ? url : nil
    }

    private func cachedSpeculativeDrafterURL(for model: ModelAsset) -> URL? {
        guard let drafter = model.enabledSpeculativeDrafter else {
            return nil
        }
        let url = localSpeculativeDrafterURL(for: drafter)
        return complete(url, expectedSize: drafter.expectedFileSizeBytes) ? url : nil
    }

    private func markExcludedFromBackup(_ url: URL) throws {
        var resourceValues = URLResourceValues()
        resourceValues.isExcludedFromBackup = true
        var mutableURL = url
        try mutableURL.setResourceValues(resourceValues)
    }

    private func prepareSharedModel(_ model: ModelAsset, restore: Bool = false) async throws {
        guard let sharedStorage else { return }
        try await sharedStorage.prepare(
            source: model.downloadURL, legacyURL: legacyModelURL(for: model),
            target: localModelURL(for: model), expectedSize: model.expectedFileSizeBytes,
            restore: restore
        )
        guard
            complete(localModelURL(for: model), expectedSize: model.expectedFileSizeBytes)
                || restore
        else {
            return
        }
        if let drafter = model.enabledSpeculativeDrafter {
            try await sharedStorage.prepare(
                source: drafter.downloadURL, legacyURL: legacyDrafterURL(for: drafter),
                target: localSpeculativeDrafterURL(for: drafter),
                expectedSize: drafter.expectedFileSizeBytes, restore: restore)
        }
        if let projector = model.multimodalProjector {
            try await sharedStorage.prepare(
                source: projector.downloadURL, legacyURL: legacyProjectorURL(for: projector),
                target: localMultimodalProjectorURL(for: projector),
                expectedSize: model.expectedProjectorFileSizeBytes, restore: restore)
        }
    }

    private func downloadManagedFile(
        from source: URL, to target: URL, legacyURL: URL, expectedSize: Int64?,
        checksum: ModelFileChecksum?,
        progress: @escaping @MainActor (ModelDownloadProgress) -> Void
    ) async throws {
        if let sharedStorage {
            try await sharedStorage.download(
                source: source, legacyURL: legacyURL, target: target, expectedSize: expectedSize,
                checksum: checksum
            ) { staging in
                try await self.downloadRequiredFile(from: source, to: staging, progress: progress)
            }
        } else {
            try await downloadFile(
                from: source, to: target, expectedFileSizeBytes: expectedSize, checksum: checksum,
                progress: progress)
        }
    }

    private func removeManagedFile(_ url: URL) async throws {
        if let sharedStorage {
            try await sharedStorage.remove(url)
        } else {
            try FileManager.default.removeItem(at: url)
        }
    }

    private func downloadMultimodalProjector(
        _ projector: LanguageModelProjectorAsset,
        for model: ModelAsset,
        checksum: ModelFileChecksum?,
        progress: ModelDownloadProgressAggregator
    ) async throws {
        let target = localMultimodalProjectorURL(for: projector)
        if try verified(
            target, expectedSize: model.expectedProjectorFileSizeBytes, checksum: checksum)
        {
            try? markExcludedFromBackup(target.deletingLastPathComponent())
            try? markExcludedFromBackup(target)
            await progress.finishProjector(bytes: fileSize(at: target))
            return
        }

        try FileManager.default.createDirectory(
            at: target.deletingLastPathComponent(), withIntermediateDirectories: true)
        try markExcludedFromBackup(projectorsDirectory)
        try markExcludedFromBackup(target.deletingLastPathComponent())

        try await downloadManagedFile(
            from: projector.downloadURL,
            to: target,
            legacyURL: legacyProjectorURL(for: projector),
            expectedSize: model.expectedProjectorFileSizeBytes, checksum: checksum
        ) { update in
            progress.updateProjector(update)
        }
        await progress.finishProjector(bytes: fileSize(at: target))
    }

    private func downloadSpeculativeDrafter(
        _ drafter: LanguageModelDrafterAsset,
        for model: ModelAsset,
        checksum: ModelFileChecksum?,
        progress: ModelDownloadProgressAggregator
    ) async throws {
        let target = localSpeculativeDrafterURL(for: drafter)
        if try verified(target, expectedSize: drafter.expectedFileSizeBytes, checksum: checksum) {
            try? markExcludedFromBackup(target.deletingLastPathComponent())
            try? markExcludedFromBackup(target)
            await progress.finishDrafter(bytes: fileSize(at: target))
            return
        }

        try FileManager.default.createDirectory(
            at: target.deletingLastPathComponent(), withIntermediateDirectories: true)
        try markExcludedFromBackup(target.deletingLastPathComponent())

        try await downloadManagedFile(
            from: drafter.downloadURL,
            to: target,
            legacyURL: legacyDrafterURL(for: drafter),
            expectedSize: drafter.expectedFileSizeBytes, checksum: checksum
        ) { update in
            progress.updateDrafter(update)
        }
        await progress.finishDrafter(bytes: fileSize(at: target))
    }

    private struct RemoteFileInfo {
        var size: Int64?
        var acceptsRanges: Bool
    }

    private func remoteFileInfoIfAvailable(at url: URL) async throws -> RemoteFileInfo? {
        var request = URLRequest(url: url)
        request.httpMethod = "HEAD"

        let (_, response) = try await URLSession.shared.data(for: request)
        guard let httpResponse = response as? HTTPURLResponse else {
            throw ModelAssetError.badResponse
        }

        let acceptsRanges = httpResponse.value(forHTTPHeaderField: "Accept-Ranges") == "bytes"
        if (200..<300).contains(httpResponse.statusCode) {
            if httpResponse.expectedContentLength > 0 {
                return RemoteFileInfo(
                    size: httpResponse.expectedContentLength, acceptsRanges: acceptsRanges)
            }
            if let contentLength = httpResponse.value(forHTTPHeaderField: "Content-Length"),
                let size = Int64(contentLength)
            {
                return RemoteFileInfo(size: size, acceptsRanges: acceptsRanges)
            }
            return RemoteFileInfo(size: nil, acceptsRanges: acceptsRanges)
        }
        if httpResponse.statusCode == 404 {
            return nil
        }
        throw ModelAssetError.badResponse
    }

    nonisolated(unsafe) static var parallelDownloadMinimumBytes: Int64 = 128 * 1024 * 1024
    nonisolated(unsafe) static var parallelDownloadChunkCount = 10

    private func downloadRequiredFile(
        from url: URL,
        to target: URL,
        progress: @escaping @MainActor (ModelDownloadProgress) -> Void
    ) async throws {
        try Task.checkCancellation()
        let request = URLRequest(url: url)

        if let parallelDownload = await parallelDownloadIfSupported(
            request: request, progress: progress)
        {
            try Task.checkCancellation()
            do {
                let (temporaryURL, response) = try await parallelDownload.download()
                try finishDownload(temporaryURL, response: response, to: target)
                return
            } catch ModelAssetError.rangeNotSupported {
                // Server ignored the Range requests; fall back to a single stream.
            }
        }

        try await requestPool.acquire()
        do {
            try Task.checkCancellation()
            try await downloadSingleFile(request: request, to: target, progress: progress)
            await requestPool.release()
        } catch {
            await requestPool.release()
            throw error
        }
    }

    private func downloadSingleFile(
        request: URLRequest, to target: URL,
        progress: @escaping @MainActor (ModelDownloadProgress) -> Void
    ) async throws {
        let downloader = ModelDownloadDelegate(progress: progress)
        let session = URLSession(configuration: .default, delegate: downloader, delegateQueue: nil)
        defer {
            session.finishTasksAndInvalidate()
        }

        let (temporaryURL, response): (URL, URLResponse)
        do {
            (temporaryURL, response) = try await downloader.download(request, using: session)
        } catch {
            if let temporaryURL = downloader.temporaryDownloadURL {
                try? FileManager.default.removeItem(at: temporaryURL)
            }
            throw error
        }
        try finishDownload(temporaryURL, response: response, to: target)
    }

    private func parallelDownloadIfSupported(
        request: URLRequest,
        progress: @escaping @MainActor (ModelDownloadProgress) -> Void
    ) async -> ParallelRangeDownload? {
        guard let url = request.url,
            let remoteInfo = try? await remoteFileInfoIfAvailable(at: url),
            let totalBytes = remoteInfo.size,
            remoteInfo.acceptsRanges,
            totalBytes >= Self.parallelDownloadMinimumBytes
        else {
            return nil
        }
        let chunkBytes = max(1, Self.parallelDownloadMinimumBytes / 2)
        let chunkCount = min(
            Self.parallelDownloadChunkCount, Int((totalBytes - 1) / chunkBytes + 1))
        return ParallelRangeDownload(
            request: request,
            totalBytes: totalBytes,
            chunkCount: chunkCount,
            requestPool: requestPool,
            progress: progress
        )
    }

    private func finishDownload(_ temporaryURL: URL, response: URLResponse, to target: URL) throws {
        guard let httpResponse = response as? HTTPURLResponse,
            (200..<300).contains(httpResponse.statusCode)
        else {
            try? FileManager.default.removeItem(at: temporaryURL)
            throw ModelAssetError.badResponse
        }

        if FileManager.default.fileExists(atPath: target.path) {
            try FileManager.default.removeItem(at: target)
        }
        do {
            try FileManager.default.moveItem(at: temporaryURL, to: target)
            try markExcludedFromBackup(target)
        } catch {
            try? FileManager.default.removeItem(at: temporaryURL)
            throw error
        }
    }
}

@MainActor
private final class ModelDownloadProgressAggregator {
    private struct Component {
        var bytesWritten: Int64
        var totalBytes: Int64?
    }

    private var model: Component
    private var projector: Component?
    private var drafter: Component?
    private let progress: @MainActor (ModelDownloadProgress) -> Void

    init(
        modelBytes: Int64,
        modelTotalBytes: Int64?,
        projectorBytes: Int64,
        projectorTotalBytes: Int64?,
        includesProjector: Bool,
        drafterBytes: Int64,
        drafterTotalBytes: Int64?,
        includesDrafter: Bool,
        progress: @escaping @MainActor (ModelDownloadProgress) -> Void
    ) {
        model = Component(bytesWritten: modelBytes, totalBytes: modelTotalBytes)
        projector =
            includesProjector
            ? Component(bytesWritten: projectorBytes, totalBytes: projectorTotalBytes)
            : nil
        drafter =
            includesDrafter
            ? Component(bytesWritten: drafterBytes, totalBytes: drafterTotalBytes)
            : nil
        self.progress = progress
    }

    func updateModel(_ update: ModelDownloadProgress) {
        model.bytesWritten = update.bytesWritten
        if update.totalBytes > 0 {
            model.totalBytes = update.totalBytes
        }
        emitCurrent()
    }

    func finishModel(bytes: Int64) {
        model.bytesWritten = bytes
        model.totalBytes = bytes
        emitCurrent()
    }

    func updateProjector(_ update: ModelDownloadProgress) {
        guard projector != nil else {
            return
        }
        projector?.bytesWritten = update.bytesWritten
        if update.totalBytes > 0 {
            projector?.totalBytes = update.totalBytes
        }
        emitCurrent()
    }

    func finishProjector(bytes: Int64) {
        guard projector != nil else {
            return
        }
        projector?.bytesWritten = bytes
        projector?.totalBytes = bytes
        emitCurrent()
    }

    func updateDrafter(_ update: ModelDownloadProgress) {
        guard drafter != nil else {
            return
        }
        drafter?.bytesWritten = update.bytesWritten
        if update.totalBytes > 0 {
            drafter?.totalBytes = update.totalBytes
        }
        emitCurrent()
    }

    func finishDrafter(bytes: Int64) {
        guard drafter != nil else {
            return
        }
        drafter?.bytesWritten = bytes
        drafter?.totalBytes = bytes
        emitCurrent()
    }

    func emitCurrent() {
        let components = [model, projector, drafter].compactMap(\.self)
        let bytesWritten = components.reduce(Int64(0)) { $0 + $1.bytesWritten }
        let totalBytes = components.reduce(Int64(0)) { total, component in
            total + (component.totalBytes ?? 0)
        }
        progress(ModelDownloadProgress(bytesWritten: bytesWritten, totalBytes: totalBytes))
    }
}

/// Downloads a single file as several concurrent HTTP range requests written to
/// disjoint offsets of one preallocated temporary file. Falls back to a
/// single-stream download when the server rejects Range requests.
private nonisolated final class ParallelRangeDownload: NSObject,
    @unchecked Sendable
{
    private let request: URLRequest
    private let totalBytes: Int64
    private let chunkRanges: [(offset: Int64, length: Int64)]
    private let progress: @MainActor (ModelDownloadProgress) -> Void
    private let temporaryURL: URL
    private let requestPool: DownloadRequestPool

    private let lock = NSLock()
    private var bytesWritten: Int64 = 0
    private var lastProgressUpdate = Date.distantPast

    init(
        request: URLRequest, totalBytes: Int64, chunkCount: Int,
        requestPool: DownloadRequestPool,
        progress: @escaping @MainActor (ModelDownloadProgress) -> Void
    ) {
        self.request = request
        self.totalBytes = totalBytes
        self.progress = progress
        self.requestPool = requestPool
        temporaryURL = FileManager.default.temporaryDirectory.appendingPathComponent(
            "SwiftLlamaCPP-\(UUID().uuidString)-\(request.url?.lastPathComponent ?? "model")"
        )

        let baseChunkLength = totalBytes / Int64(chunkCount)
        var ranges: [(offset: Int64, length: Int64)] = []
        var offset: Int64 = 0
        for index in 0..<chunkCount {
            let length = index == chunkCount - 1 ? totalBytes - offset : baseChunkLength
            ranges.append((offset, length))
            offset += length
        }
        chunkRanges = ranges
        super.init()
    }

    func download() async throws -> (URL, URLResponse) {
        try Task.checkCancellation()
        guard FileManager.default.createFile(atPath: temporaryURL.path, contents: nil) else {
            throw ModelAssetError.badResponse
        }
        do {
            let firstResponse = try await withThrowingTaskGroup(of: HTTPURLResponse.self) { group in
                for (index, range) in chunkRanges.enumerated() {
                    group.addTask { [self] in
                        try await requestPool.acquire()
                        do {
                            let response = try await downloadChunk(
                                index: index, offset: range.offset, length: range.length)
                            await requestPool.release()
                            return response
                        } catch {
                            await requestPool.release()
                            throw error
                        }
                    }
                }
                var firstResponse: HTTPURLResponse?
                for try await response in group where firstResponse == nil {
                    firstResponse = response
                }
                guard let firstResponse else {
                    throw ModelAssetError.badResponse
                }
                return firstResponse
            }
            return (temporaryURL, firstResponse)
        } catch {
            try? FileManager.default.removeItem(at: temporaryURL)
            throw error
        }
    }

    private func downloadChunk(index: Int, offset: Int64, length: Int64) async throws
        -> HTTPURLResponse
    {
        guard let fileHandle = FileHandle(forWritingAtPath: temporaryURL.path) else {
            throw ModelAssetError.badResponse
        }
        defer {
            try? fileHandle.close()
        }
        try Task.checkCancellation()
        try fileHandle.seek(toOffset: UInt64(offset))

        let delegate = ChunkDownloadDelegate(
            fileHandle: fileHandle,
            expectedLength: length,
            recordBytes: { [self] count in
                recordChunkBytes(count)
            })

        let session = URLSession(configuration: .default, delegate: delegate, delegateQueue: nil)
        defer {
            session.finishTasksAndInvalidate()
        }

        var chunkRequest = request
        chunkRequest.setValue(
            "bytes=\(offset)-\(offset + length - 1)", forHTTPHeaderField: "Range")
        return try await delegate.run(chunkRequest, in: session)
    }

    private func recordChunkBytes(_ count: Int64) {
        lock.lock()
        bytesWritten += count
        let now = Date()
        let shouldUpdate = now.timeIntervalSince(lastProgressUpdate) >= 0.2
        if shouldUpdate {
            lastProgressUpdate = now
        }
        let written = bytesWritten
        lock.unlock()

        guard shouldUpdate else {
            return
        }
        Task { @MainActor in
            progress(ModelDownloadProgress(bytesWritten: written, totalBytes: totalBytes))
        }
    }
}

/// Writes one HTTP range response body sequentially into a file handle that
/// has already been seeked to the chunk's start offset.
nonisolated final class ChunkDownloadDelegate: NSObject, URLSessionDataDelegate,
    @unchecked Sendable
{
    private let fileHandle: FileHandle
    private let expectedLength: Int64
    private let recordBytes: (Int64) -> Void

    private let lock = NSLock()
    private var continuation: CheckedContinuation<HTTPURLResponse, Error>?
    private var task: URLSessionDataTask?
    private var response: HTTPURLResponse?
    private var writtenBytes: Int64 = 0
    private var isCancelled = false
    private var failure: Error?

    init(fileHandle: FileHandle, expectedLength: Int64, recordBytes: @escaping (Int64) -> Void) {
        self.fileHandle = fileHandle
        self.expectedLength = expectedLength
        self.recordBytes = recordBytes
    }

    func run(_ request: URLRequest, in session: URLSession) async throws -> HTTPURLResponse {
        defer {
            lock.withLock { task = nil }
        }
        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                lock.lock()
                guard !isCancelled else {
                    lock.unlock()
                    continuation.resume(throwing: ModelAssetError.cancelled)
                    return
                }
                let task = session.dataTask(with: request)
                self.continuation = continuation
                self.task = task
                lock.unlock()
                task.resume()
            }
        } onCancel: {
            self.cancel()
        }
    }

    func cancel() {
        lock.lock()
        isCancelled = true
        let task = self.task
        lock.unlock()
        task?.cancel()
        // Only the terminal delegate callback resumes an active request. Its
        // serial queue has then drained every write before downloadChunk closes.
    }

    func urlSession(
        _ session: URLSession,
        dataTask: URLSessionDataTask,
        didReceive response: URLResponse,
        completionHandler: @escaping (URLSession.ResponseDisposition) -> Void
    ) {
        guard let httpResponse = response as? HTTPURLResponse, httpResponse.statusCode == 206 else {
            lock.lock()
            failure = ModelAssetError.rangeNotSupported
            lock.unlock()
            completionHandler(.cancel)
            return
        }
        lock.lock()
        self.response = httpResponse
        lock.unlock()
        completionHandler(.allow)
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
        lock.lock()
        guard !isCancelled, failure == nil else {
            lock.unlock()
            return
        }
        do {
            guard Int64(data.count) <= expectedLength - writtenBytes else {
                throw ModelAssetError.badResponse
            }
            try fileHandle.write(contentsOf: data)
            writtenBytes += Int64(data.count)
            lock.unlock()
            recordBytes(Int64(data.count))
        } catch {
            failure = error
            lock.unlock()
            dataTask.cancel()
        }
    }

    func urlSession(
        _ session: URLSession,
        task: URLSessionTask,
        didCompleteWithError error: Error?
    ) {
        lock.lock()
        let continuation = self.continuation
        self.continuation = nil
        let failure = self.failure
        let isCancelled = self.isCancelled
        let response = self.response
        let writtenBytes = self.writtenBytes
        lock.unlock()
        guard let continuation else {
            return
        }
        if isCancelled {
            continuation.resume(throwing: ModelAssetError.cancelled)
            return
        }
        if let failure {
            continuation.resume(throwing: failure)
            return
        }
        if let error {
            if (error as? URLError)?.code == .cancelled {
                continuation.resume(throwing: ModelAssetError.cancelled)
            } else {
                continuation.resume(throwing: error)
            }
            return
        }

        guard let response else {
            continuation.resume(throwing: ModelAssetError.badResponse)
            return
        }
        if writtenBytes != self.expectedLength {
            continuation.resume(throwing: ModelAssetError.badResponse)
            return
        }
        continuation.resume(returning: response)
    }
}

private final class ModelDownloadDelegate: NSObject, URLSessionDownloadDelegate,
    @unchecked Sendable
{
    private static let progressUpdateInterval: TimeInterval = 0.2

    private let progress: @MainActor (ModelDownloadProgress) -> Void
    private let lock = NSLock()
    private var continuation: CheckedContinuation<(URL, URLResponse), Error>?
    private var downloadTask: URLSessionDownloadTask?
    private var durableDownloadLocation: URL?
    private var lastProgressUpdate = Date.distantPast
    private var isCancelled = false
    private var failure: Error?

    var temporaryDownloadURL: URL? {
        lock.lock()
        defer {
            lock.unlock()
        }
        return durableDownloadLocation
    }

    init(progress: @escaping @MainActor (ModelDownloadProgress) -> Void) {
        self.progress = progress
    }

    func download(_ request: URLRequest, using session: URLSession) async throws -> (
        URL, URLResponse
    ) {
        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                lock.lock()
                guard !isCancelled else {
                    lock.unlock()
                    continuation.resume(throwing: ModelAssetError.cancelled)
                    return
                }
                let task = session.downloadTask(with: request)
                self.continuation = continuation
                self.downloadTask = task
                lock.unlock()
                task.resume()
            }
        } onCancel: {
            self.cancel()
        }
    }

    func cancel() {
        let task: URLSessionDownloadTask?
        lock.lock()
        isCancelled = true
        task = downloadTask
        lock.unlock()

        task?.cancel()
    }

    func urlSession(
        _ session: URLSession,
        downloadTask: URLSessionDownloadTask,
        didWriteData bytesWritten: Int64,
        totalBytesWritten: Int64,
        totalBytesExpectedToWrite: Int64
    ) {
        let isComplete =
            totalBytesExpectedToWrite > 0 && totalBytesWritten >= totalBytesExpectedToWrite
        lock.lock()
        let now = Date()
        let shouldUpdate =
            isComplete
            || now.timeIntervalSince(lastProgressUpdate) >= Self.progressUpdateInterval
        if shouldUpdate {
            lastProgressUpdate = now
        }
        lock.unlock()

        guard shouldUpdate else {
            return
        }

        Task { @MainActor in
            progress(
                ModelDownloadProgress(
                    bytesWritten: totalBytesWritten,
                    totalBytes: max(totalBytesExpectedToWrite, 0)
                )
            )
        }
    }

    func urlSession(
        _ session: URLSession,
        downloadTask: URLSessionDownloadTask,
        didFinishDownloadingTo location: URL
    ) {
        let durableURL = FileManager.default.temporaryDirectory
            .appendingPathComponent(
                "SwiftLlamaCPP-\(UUID().uuidString)-\(location.lastPathComponent)")

        do {
            if FileManager.default.fileExists(atPath: durableURL.path) {
                try FileManager.default.removeItem(at: durableURL)
            }
            try FileManager.default.copyItem(at: location, to: durableURL)
            lock.lock()
            durableDownloadLocation = durableURL
            lock.unlock()
        } catch {
            lock.lock()
            failure = error
            lock.unlock()
        }
    }

    func urlSession(
        _ session: URLSession,
        task: URLSessionTask,
        didCompleteWithError error: Error?
    ) {
        let continuation: CheckedContinuation<(URL, URLResponse), Error>?
        let durableDownloadLocation: URL?

        lock.lock()
        continuation = self.continuation
        self.continuation = nil
        self.downloadTask = nil
        durableDownloadLocation = self.durableDownloadLocation
        let isCancelled = self.isCancelled
        let failure = self.failure
        lock.unlock()

        guard let continuation else {
            return
        }

        if isCancelled {
            continuation.resume(throwing: ModelAssetError.cancelled)
            return
        }
        if let failure {
            continuation.resume(throwing: failure)
            return
        }
        if let error {
            if (error as? URLError)?.code == .cancelled {
                continuation.resume(throwing: ModelAssetError.cancelled)
            } else {
                continuation.resume(throwing: error)
            }
            return
        }

        guard let durableDownloadLocation, let response = task.response else {
            continuation.resume(throwing: ModelAssetError.badResponse)
            return
        }

        continuation.resume(returning: (durableDownloadLocation, response))
    }

}

public enum ModelAssetError: LocalizedError {
    case badResponse
    case cancelled
    case rangeNotSupported
    case fileSizeMismatch

    public var errorDescription: String? {
        switch self {
        case .badResponse:
            "Hugging Face did not return the model file."
        case .cancelled:
            "Download canceled."
        case .rangeNotSupported:
            "The server does not support partial downloads."
        case .fileSizeMismatch:
            "The downloaded file does not match its expected size."
        }
    }
}
