import Foundation

public actor HuggingFaceModelAssetManager {
    private let catalog: [ModelAsset]
    private let applicationSupportDirectory: URL
    private let sharedStorage: SharedModelStorage?
    private let metadataResolver: @Sendable (URL) async throws -> ModelFileMetadata?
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
            metadataResolver: { try await ModelFileMetadata.fromHuggingFace($0) })
    }

    init(
        catalog: [ModelAsset] = [], applicationSupportDirectory: URL,
        sharedStorage: SharedModelStorage? = nil,
        checksumResolver: @escaping @Sendable (URL) async throws -> ModelFileChecksum?
    ) {
        self.init(
            catalog: catalog, applicationSupportDirectory: applicationSupportDirectory,
            sharedStorage: sharedStorage,
            metadataResolver: { url in
                try await checksumResolver(url).map {
                    ModelFileMetadata(sizeBytes: nil, checksum: $0)
                }
            })
    }

    init(
        catalog: [ModelAsset] = [], applicationSupportDirectory: URL,
        sharedStorage: SharedModelStorage? = nil,
        metadataResolver: @escaping @Sendable (URL) async throws -> ModelFileMetadata?
    ) {
        self.catalog = catalog
        self.applicationSupportDirectory = applicationSupportDirectory
        self.sharedStorage = sharedStorage
        self.metadataResolver = metadataResolver
    }

    public func statuses() async -> [ModelDownloadStatus] {
        await statuses(for: catalog)
    }

    private func resolvedMetadata(for source: URL) async throws -> ModelFileMetadata? {
        let metadata: ModelFileMetadata?
        do {
            metadata = try await metadataResolver(source)
        } catch let error as URLError where error.code == .cancelled {
            throw CancellationError()
        }
        // Any Hub-host source (any scheme) must yield a checksum: a missing digest
        // is never silently downgraded to unverified, whatever the URL
        // shape (`/resolve/`, `/blob/`, or otherwise). The metadata fetcher
        // only resolves `/resolve/` URLs, so other Hub shapes fail closed
        // here instead of publishing HTML error pages as models.
        if ModelFileChecksum.isHubHost(source), metadata?.checksum == nil {
            throw ModelDownloadIntegrityError.missingChecksum
        }
        return metadata
    }

    /// Enforces a verification policy for one catalog component: under
    /// `.hubMetadataRequired` a component without a Hub digest cannot be
    /// downloaded or reused.
    private func requireChecksum(
        _ metadata: ModelFileMetadata?, source: URL,
        policy: ModelDownloadVerificationPolicy
    ) throws {
        if policy == .hubMetadataRequired, metadata?.checksum == nil {
            throw ModelAssetError.verificationRequired(source.host)
        }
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
            let knownLegacyPaths = Set(knownModelPaths(knownModels, legacy: true))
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
        let knownPaths = Set(knownModelPaths(knownModels))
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

    /// Presence of a model's files. This is not an integrity check: a
    /// `complete` result says every required file exists, not that its
    /// bytes match the Hub digest. Use `verify(_:)` for integrity, or
    /// `downloadLanguageModel` (which verifies before publication and
    /// before reuse). Note this call also adopts legacy private files
    /// into shared storage when migration is pending.
    public func status(for model: ModelAsset) async -> ModelDownloadStatus {
        try? await prepareSharedModel(model)
        let url = localModelURL(for: model)
        let drafterURL = cachedSpeculativeDrafterURL(for: model)
        let hasRequiredDrafter =
            model.defaultEnabledSpeculativeDrafter == nil || drafterURL != nil
        let hasRequiredShards =
            hasDistinctShardTargets(model)
            && model.additionalShards.allSatisfy {
                complete(shardURL(for: $0, model: model))
            }
        let projectorURL = cachedMultimodalProjectorURL(for: model)
        // Requiring a projector the asset does not have can never be
        // satisfied by any download; treat the flag as inert in that case.
        let hasRequiredProjector =
            model.multimodalProjector == nil || !model.projectorIsRequired || projectorURL != nil
        guard complete(url) else {
            return ModelDownloadStatus(model: model, state: .missing)
        }
        try? markExcludedFromBackup(url.deletingLastPathComponent())
        try? markExcludedFromBackup(url)
        let isComplete = hasRequiredDrafter && hasRequiredShards && hasRequiredProjector
        return ModelDownloadStatus(
            model: model,
            state: isComplete ? .complete(url) : .incomplete(url),
            multimodalProjectorURL: projectorURL,
            speculativeDrafterURL: drafterURL
        )
    }

    /// Verifies every present component against Hub metadata and returns
    /// the presence status. Throws `ModelDownloadIntegrityError` on a
    /// checksum mismatch; HTTP failures from the metadata probes propagate
    /// as `ModelAssetError.httpStatus`. Missing files simply report
    /// `.missing` / `.incomplete`. Files at local file URLs have no Hub
    /// metadata and are reported by presence only; remote files without a
    /// digest throw under the default `.hubMetadataRequired` policy (pass
    /// `.allowUnverified` only for trusted non-Hub origins). Only the
    /// default-enabled drafter is verified, matching `status`.
    public func verify(
        _ model: ModelAsset,
        verification: ModelDownloadVerificationPolicy = .hubMetadataRequired
    ) async throws -> ModelDownloadStatus {
        try Task.checkCancellation()
        let status = await status(for: model)
        guard status.state != .missing else { return status }

        func verifyPresent(_ url: URL, source: URL) async throws {
            guard complete(url) else { return }
            guard let metadata = try await resolvedMetadata(for: source) else {
                if !source.isFileURL {
                    try requireChecksum(nil, source: source, policy: verification)
                }
                return
            }
            try await metadata.checksum.verify(offActor: url)
        }

        try await verifyPresent(localModelURL(for: model), source: model.downloadURL)
        for shard in model.additionalShards {
            try await verifyPresent(
                shardURL(for: shard, model: model), source: shard.downloadURL)
        }
        if let drafter = model.defaultEnabledSpeculativeDrafter {
            try await verifyPresent(
                localSpeculativeDrafterURL(for: drafter), source: drafter.downloadURL)
        }
        if let projector = model.multimodalProjector {
            try await verifyPresent(
                localMultimodalProjectorURL(for: projector), source: projector.downloadURL)
        }
        return status
    }

    /// Downloads a catalog model and its required companions.
    /// Under the default `.hubMetadataRequired` policy every remote
    /// component must resolve a Hub digest (fail-closed reuse included);
    /// catalogs serving custom non-Hub URLs must explicitly pass
    /// `.allowUnverified` at the call site so the trust decision is
    /// visible in app code. Hub-host URLs always fail closed regardless
    /// of policy.
    public func downloadLanguageModel(
        _ model: ModelAsset,
        verification: ModelDownloadVerificationPolicy = .hubMetadataRequired,
        progress: @escaping @MainActor (ModelDownloadProgress) -> Void
    ) async throws {
        guard activeDownloads[model.id] == nil else {
            throw ModelAssetError.alreadyDownloading(model.id)
        }
        // Register the whole operation before its first suspension, including all
        // HEAD probes and transitions between model, drafter, and projector files.
        let download = Task {
            try await performLanguageModelDownload(
                model, verification: verification, progress: progress)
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
                throw CancellationError()
            }
            throw error
        }
    }

    /// Downloads one file with the same parallel range transport as managed
    /// model files. Hugging Face files are verified against the SHA-256 or
    /// Git blob SHA-1 from Hub metadata — never a caller-provided digest.
    /// Existing files are verified before reuse; failed downloads preserve
    /// the destination. Non-Hub URLs have no digest source: they require
    /// an explicit `verification: .allowUnverified`.
    public func downloadFile(
        from url: URL,
        to destination: URL,
        verification: ModelDownloadVerificationPolicy = .hubMetadataRequired,
        progress: @escaping @MainActor (ModelDownloadProgress) -> Void
    ) async throws {
        try Task.checkCancellation()
        let target = destination.standardizedFileURL
        guard activeFileTargets.insert(target).inserted else {
            throw ModelAssetError.duplicateFileTarget
        }
        defer { activeFileTargets.remove(target) }
        let metadata = try await resolvedMetadata(for: url)
        if verification == .hubMetadataRequired, metadata?.checksum == nil {
            throw ModelAssetError.verificationRequired(url.host)
        }
        try await downloadFile(
            from: url, to: destination,
            metadata: metadata, registered: true, progress: progress)
    }

    private func downloadFile(
        from url: URL, to destination: URL,
        metadata: ModelFileMetadata?, registered: Bool = false,
        progress: @escaping @MainActor (ModelDownloadProgress) -> Void
    ) async throws {
        try Task.checkCancellation()
        let target = destination.standardizedFileURL
        if !registered {
            guard activeFileTargets.insert(target).inserted else {
                throw ModelAssetError.duplicateFileTarget
            }
        }
        defer { if !registered { activeFileTargets.remove(target) } }
        if try await verified(target, checksum: metadata?.checksum) {
            let bytes = fileSize(at: target)
            await progress(ModelDownloadProgress(bytesWritten: bytes, totalBytes: bytes))
            return
        }
        let parent = target.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: parent, withIntermediateDirectories: true)
        try markExcludedFromBackup(parent)
        let staging = parent.appendingPathComponent(".download-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: staging) }
        try await downloadRequiredFile(
            from: url, to: staging, metadata: metadata, progress: progress)
        try Task.checkCancellation()
        if let checksum = metadata?.checksum {
            try await checksum.verify(offActor: staging, displayName: target.lastPathComponent)
        }
        try Task.checkCancellation()
        if FileManager.default.fileExists(atPath: target.path) {
            _ = try FileManager.default.replaceItemAt(target, withItemAt: staging)
        } else {
            try FileManager.default.moveItem(at: staging, to: target)
        }
        let bytes = fileSize(at: target)
        await progress(ModelDownloadProgress(bytesWritten: bytes, totalBytes: bytes))
    }

    private func performLanguageModelDownload(
        _ model: ModelAsset,
        verification: ModelDownloadVerificationPolicy,
        progress: @escaping @MainActor (ModelDownloadProgress) -> Void
    ) async throws {
        try Task.checkCancellation()
        guard model.isRemote else {
            return
        }
        guard hasDistinctShardTargets(model) else { throw ModelAssetError.invalidSplit }
        if let sharedStorage, !sharedStorage.isAvailable {
            throw SharedModelStorageError.unavailable
        }
        try await prepareSharedModel(model, restore: true)

        let target = localModelURL(for: model)
        let modelMetadata = try await resolvedMetadata(for: model.downloadURL)
        try requireChecksum(modelMetadata, source: model.downloadURL, policy: verification)
        let modelSize = modelMetadata?.sizeBytes
        let modelChecksum = modelMetadata?.checksum
        let modelExists = try await verified(
            target, checksum: modelChecksum)
        var shards:
            [(asset: ModelAssetShard, target: URL, metadata: ModelFileMetadata?, exists: Bool)] =
                []
        for shard in model.additionalShards {
            let url = shardURL(for: shard, model: model)
            let metadata = try await resolvedMetadata(for: shard.downloadURL)
            try requireChecksum(metadata, source: shard.downloadURL, policy: verification)
            let exists = try await verified(url, checksum: metadata?.checksum)
            shards.append((shard, url, metadata, exists))
        }
        let drafter = model.defaultEnabledSpeculativeDrafter
        let drafterTarget = drafter.map(localSpeculativeDrafterURL)
        let drafterMetadata: ModelFileMetadata?
        if let drafter {
            drafterMetadata = try await resolvedMetadata(for: drafter.downloadURL)
        } else {
            drafterMetadata = nil
        }
        if let drafter {
            try requireChecksum(drafterMetadata, source: drafter.downloadURL, policy: verification)
        }
        let drafterSize = drafterMetadata?.sizeBytes
        let drafterChecksum = drafterMetadata?.checksum
        var drafterExists = false
        if let drafterTarget {
            drafterExists = try await verified(drafterTarget, checksum: drafterChecksum)
        }
        let projector = model.multimodalProjector
        let projectorTarget = projector.map(localMultimodalProjectorURL)
        var projectorExists =
            projectorTarget.map(complete)
            ?? false
        var projectorRemoteInfo: RemoteFileInfo?
        var projectorMetadata: ModelFileMetadata?
        if let projector {
            do {
                projectorMetadata = try await resolvedMetadata(for: projector.downloadURL)
                if let metadata = projectorMetadata {
                    projectorRemoteInfo = RemoteFileInfo(
                        size: metadata.sizeBytes,
                        acceptsRanges: metadata.acceptsRanges)
                } else if !projectorExists {
                    projectorRemoteInfo = try await remoteFileInfoIfAvailable(
                        at: projector.downloadURL)
                }
            } catch ModelAssetError.httpStatus(code: 404, host: _)
                where !model.projectorIsRequired
            {
                // Optional projectors may be absent upstream; an existing
                // local copy is then governed by the checksum enforcement
                // below. Every transferred file still needs a checksum.
            }
            if model.projectorIsRequired, !projectorExists,
                projectorRemoteInfo == nil
            {
                throw ModelAssetError.missingProjector(projector.fileName)
            }
            if let projectorTarget, projectorMetadata != nil {
                projectorExists = try await verified(
                    projectorTarget, checksum: projectorMetadata?.checksum)
            }
        }
        let projectorAvailable = projectorExists || projectorRemoteInfo != nil
        let projectorSize = projectorMetadata?.sizeBytes ?? projectorRemoteInfo?.size
        let shouldDownloadProjector =
            projector != nil && !projectorExists && projectorAvailable
        if let projector, projectorMetadata?.checksum == nil,
            !projector.downloadURL.isFileURL, shouldDownloadProjector || projectorExists
        {
            try requireChecksum(
                projectorMetadata, source: projector.downloadURL, policy: verification)
        }
        let cachedProjectorSize = projectorTarget.map(fileSize) ?? 0

        let aggregator = await ModelDownloadProgressAggregator(
            modelBytes: modelExists ? fileSize(at: target) : 0,
            modelTotalBytes: modelExists ? fileSize(at: target) : modelSize,
            shards: shards.map { shard in
                let cached = shard.exists ? fileSize(at: shard.target) : 0
                return (
                    cached,
                    shard.exists
                        ? cached
                        : shard.metadata?.sizeBytes
                )
            },
            projectorBytes: projectorExists ? cachedProjectorSize : 0,
            projectorTotalBytes: projectorExists
                ? cachedProjectorSize
                : projectorSize,
            includesProjector: projectorExists || shouldDownloadProjector,
            drafterBytes: drafterExists ? drafterTarget.map(fileSize) ?? 0 : 0,
            drafterTotalBytes: drafterExists
                ? drafterTarget.map(fileSize)
                : drafterSize,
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
                metadata: modelMetadata,
                progress: { update in
                    aggregator.updateModel(update)
                }
            )
            await aggregator.finishModel(bytes: fileSize(at: target))
        }

        for (index, shard) in shards.enumerated() where !shard.exists {
            try await downloadManagedFile(
                from: shard.asset.downloadURL,
                to: shard.target,
                legacyURL: shardURL(for: shard.asset, model: model, legacy: true),
                metadata: shard.metadata
            ) { update in
                aggregator.updateShard(index, progress: update)
            }
            let bytes = fileSize(at: shard.target)
            await aggregator.updateShard(
                index, progress: ModelDownloadProgress(bytesWritten: bytes, totalBytes: bytes))
        }

        if let drafter, !drafterExists {
            try await downloadSpeculativeDrafter(
                drafter, for: model, metadata: drafterMetadata, progress: aggregator)
        }

        if let projector, shouldDownloadProjector {
            try await downloadMultimodalProjector(
                projector,
                for: model,
                metadata: projectorMetadata,
                progress: aggregator
            )
        }
        await aggregator.emitCurrent()
    }

    public func cancelLanguageModelDownload(_ model: ModelAsset) {
        guard model.isRemote else {
            return
        }
        activeDownloads[model.id]?.cancel()
    }

    /// Deletes a model's files. Companions shared with any model in
    /// `preservingModelsFor` — the main file, shards, and drafter alike —
    /// are kept; list every other catalog model that might share targets.
    public func deleteLanguageModel(
        _ model: ModelAsset,
        preservingModelsFor knownModels: [ModelAsset] = [],
        removeOrphanedProjectors: Bool = true
    ) async throws {
        guard hasDistinctShardTargets(model) else { throw ModelAssetError.invalidSplit }
        // Explicit deletion also applies to locally discovered files.
        let target = localModelURL(for: model)
        let mainShared = knownModels.contains { other in
            guard other.id != model.id || other.downloadURL != model.downloadURL
            else { return false }
            return localModelURL(for: other).standardizedFileURL == target.standardizedFileURL
        }
        if !mainShared, FileManager.default.fileExists(atPath: target.path) {
            try await removeManagedFile(target)
        }
        for shard in model.additionalShards {
            let url = shardURL(for: shard, model: model)
            let shared = knownModels.contains { other in
                guard other.id != model.id || other.downloadURL != model.downloadURL
                else { return false }
                return other.additionalShards.contains {
                    shardURL(for: $0, model: other).standardizedFileURL == url.standardizedFileURL
                }
            }
            if !shared && FileManager.default.fileExists(atPath: url.path) {
                try await removeManagedFile(url)
            }
        }
        if let drafter = model.speculativeDrafter {
            let drafterTarget = localSpeculativeDrafterURL(for: drafter)
            let shared = knownModels.contains { other in
                guard other.id != model.id || other.downloadURL != model.downloadURL,
                    let otherDrafter = other.speculativeDrafter
                else { return false }
                return localSpeculativeDrafterURL(for: otherDrafter).standardizedFileURL
                    == drafterTarget.standardizedFileURL
            }
            if !shared && FileManager.default.fileExists(atPath: drafterTarget.path) {
                try await removeManagedFile(drafterTarget)
            }
        }

        if removeOrphanedProjectors {
            let remainingModels = knownModels.filter { $0.id != model.id }
            try await removeOrphanedMultimodalProjectors(preserving: remainingModels)
        }
    }

    public nonisolated func localModelURL(for model: ModelAsset) -> URL {
        let legacy = legacyModelURL(for: model)
        return sharedStorage?.localURL(
            source: model.downloadURL, legacyURL: legacy,
            legacyDirectory: applicationSupportDirectory) ?? legacy
    }

    private nonisolated func legacyModelURL(for model: ModelAsset) -> URL {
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

    private nonisolated func shardURL(for shard: ModelAssetShard, model: ModelAsset, legacy: Bool = false)
        -> URL
    {
        let primary = legacy ? legacyModelURL(for: model) : localModelURL(for: model)
        return primary.deletingLastPathComponent().appendingPathComponent(
            Self.sanitizedPathComponent(shard.downloadURL.lastPathComponent))
    }

    private nonisolated func knownModelPaths(_ models: [ModelAsset], legacy: Bool = false) -> [String] {
        models.flatMap { model in
            let primary = legacy ? legacyModelURL(for: model) : localModelURL(for: model)
            let shards = model.additionalShards.map {
                shardURL(for: $0, model: model, legacy: legacy)
            }
            return ([primary] + shards).map { $0.standardizedFileURL.path }
        }
    }

    private func hasDistinctShardTargets(_ model: ModelAsset) -> Bool {
        let targets = knownModelPaths([model]).map { $0.lowercased() }
        return Set(targets).count == targets.count
    }

    public nonisolated func localMultimodalProjectorURL(for projector: LanguageModelProjectorAsset) -> URL {
        let legacy = legacyProjectorURL(for: projector)
        return sharedStorage?.localURL(
            source: projector.downloadURL, legacyURL: legacy,
            legacyDirectory: applicationSupportDirectory, projector: true) ?? legacy
    }

    private nonisolated func legacyProjectorURL(for projector: LanguageModelProjectorAsset) -> URL {
        applicationSupportDirectory.appendingPathComponent("Models/MultimodalProjectors")
            .appendingPathComponent(projector.storageDirectoryName, isDirectory: true)
            .appendingPathComponent(projector.fileName)
    }

    public nonisolated func localSpeculativeDrafterURL(for drafter: LanguageModelDrafterAsset) -> URL {
        let legacy = legacyDrafterURL(for: drafter)
        return sharedStorage?.localURL(
            source: drafter.downloadURL, legacyURL: legacy,
            legacyDirectory: applicationSupportDirectory) ?? legacy
    }

    private nonisolated func legacyDrafterURL(for drafter: LanguageModelDrafterAsset) -> URL {
        if let source = HuggingFaceGGUFSource(url: drafter.downloadURL) {
            return Self.appendingHuggingFaceStoragePath(
                source.repositoryPathComponents + source.filePathComponents,
                to: applicationSupportDirectory.appendingPathComponent("Models")
            )
        }
        return applicationSupportDirectory.appendingPathComponent("Models/\(drafter.fileName)")
    }

    public func removeOrphanedMultimodalProjectors(preserving models: [ModelAsset]) async throws {
        // Preserve by catalog membership, whether or not the model file
        // has been downloaded yet.
        let activeStorageNames = Set(
            models.compactMap { model -> String? in
                guard let projector = model.multimodalProjector else { return nil }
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

    private nonisolated var modelsDirectory: URL {
        (sharedStorage?.directory(fallback: applicationSupportDirectory)
            ?? applicationSupportDirectory)
            .appendingPathComponent("Models", isDirectory: true)
    }

    private nonisolated var projectorsDirectory: URL {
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

    private func complete(_ url: URL) -> Bool {
        guard let values = try? url.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey]),
            values.isRegularFile == true, (values.fileSize ?? 0) > 0
        else { return false }
        return true
    }

    private func matchesChecksum(_ url: URL, checksum: ModelFileChecksum?) async throws -> Bool {
        guard let checksum else { return true }
        do {
            try await checksum.verify(offActor: url)
            return true
        } catch ModelDownloadIntegrityError.checksumMismatch { return false }
    }

    private func verified(_ url: URL, checksum: ModelFileChecksum?) async throws
        -> Bool
    {
        guard complete(url) else { return false }
        return try await matchesChecksum(url, checksum: checksum)
    }

    private func cachedMultimodalProjectorURL(for model: ModelAsset) -> URL? {
        guard let projector = model.multimodalProjector else {
            return nil
        }
        let url = localMultimodalProjectorURL(for: projector)
        return complete(url) ? url : nil
    }

    private func cachedSpeculativeDrafterURL(for model: ModelAsset) -> URL? {
        guard let drafter = model.defaultEnabledSpeculativeDrafter else {
            return nil
        }
        let url = localSpeculativeDrafterURL(for: drafter)
        return complete(url) ? url : nil
    }

    private func markExcludedFromBackup(_ url: URL) throws {
        var resourceValues = URLResourceValues()
        resourceValues.isExcludedFromBackup = true
        var mutableURL = url
        try mutableURL.setResourceValues(resourceValues)
    }

    private func prepareSharedModel(_ model: ModelAsset, restore: Bool = false) async throws {
        guard let sharedStorage else { return }
        guard hasDistinctShardTargets(model) else { throw ModelAssetError.invalidSplit }
        try await sharedStorage.prepare(
            source: model.downloadURL, legacyURL: legacyModelURL(for: model),
            target: localModelURL(for: model),
            restore: restore
        )
        guard
            complete(localModelURL(for: model))
                || restore
        else {
            return
        }
        for shard in model.additionalShards {
            try await sharedStorage.prepare(
                source: shard.downloadURL,
                legacyURL: shardURL(for: shard, model: model, legacy: true),
                target: shardURL(for: shard, model: model), restore: restore)
        }
        if let drafter = model.defaultEnabledSpeculativeDrafter {
            try await sharedStorage.prepare(
                source: drafter.downloadURL, legacyURL: legacyDrafterURL(for: drafter),
                target: localSpeculativeDrafterURL(for: drafter),
                restore: restore)
        }
        if let projector = model.multimodalProjector {
            try await sharedStorage.prepare(
                source: projector.downloadURL, legacyURL: legacyProjectorURL(for: projector),
                target: localMultimodalProjectorURL(for: projector),
                restore: restore)
        }
    }

    private func downloadManagedFile(
        from source: URL, to target: URL, legacyURL: URL,
        metadata: ModelFileMetadata?,
        progress: @escaping @MainActor (ModelDownloadProgress) -> Void
    ) async throws {
        if let sharedStorage {
            try await sharedStorage.download(
                source: source, legacyURL: legacyURL, target: target,
                checksum: metadata?.checksum
            ) { staging in
                try await self.downloadRequiredFile(
                    from: source, to: staging, metadata: metadata, progress: progress)
            }
        } else {
            try await downloadFile(
                from: source, to: target, metadata: metadata,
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
        metadata: ModelFileMetadata?,
        progress: ModelDownloadProgressAggregator
    ) async throws {
        let target = localMultimodalProjectorURL(for: projector)
        if try await verified(
            target, checksum: metadata?.checksum)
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
            metadata: metadata
        ) { update in
            progress.updateProjector(update)
        }
        await progress.finishProjector(bytes: fileSize(at: target))
    }

    private func downloadSpeculativeDrafter(
        _ drafter: LanguageModelDrafterAsset,
        for model: ModelAsset,
        metadata: ModelFileMetadata?,
        progress: ModelDownloadProgressAggregator
    ) async throws {
        let target = localSpeculativeDrafterURL(for: drafter)
        if try await verified(target, checksum: metadata?.checksum) {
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
            metadata: metadata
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
        request.timeoutInterval = 30

        let (_, response) = try await URLSession.shared.data(for: request)
        guard let httpResponse = response as? HTTPURLResponse else {
            throw ModelAssetError.invalidResponse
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
        throw ModelDownloadHTTPResponse.httpError(httpResponse)
    }

    nonisolated(unsafe) static var parallelDownloadMinimumBytes: Int64 = 128 * 1024 * 1024
    nonisolated(unsafe) static var parallelDownloadChunkCount = 10

    private func downloadRequiredFile(
        from url: URL,
        to target: URL,
        metadata: ModelFileMetadata?,
        progress: @escaping @MainActor (ModelDownloadProgress) -> Void
    ) async throws {
        try Task.checkCancellation()
        let request = URLRequest(url: url)

        if let parallelDownload = await parallelDownloadIfSupported(
            request: request, metadata: metadata, progress: progress)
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
        metadata: ModelFileMetadata?,
        progress: @escaping @MainActor (ModelDownloadProgress) -> Void
    ) async -> ParallelRangeDownload? {
        guard let url = request.url else { return nil }
        let remoteInfo: RemoteFileInfo?
        if let metadata, metadata.sizeBytes != nil {
            remoteInfo = RemoteFileInfo(
                size: metadata.sizeBytes, acceptsRanges: metadata.acceptsRanges)
        } else {
            remoteInfo = try? await remoteFileInfoIfAvailable(at: url)
        }
        guard let remoteInfo,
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
        guard let httpResponse = response as? HTTPURLResponse else {
            try? FileManager.default.removeItem(at: temporaryURL)
            throw ModelAssetError.invalidResponse
        }
        guard (200..<300).contains(httpResponse.statusCode)
        else {
            try? FileManager.default.removeItem(at: temporaryURL)
            throw ModelDownloadHTTPResponse.httpError(httpResponse)
        }

        do {
            if FileManager.default.fileExists(atPath: target.path) {
                _ = try FileManager.default.replaceItemAt(target, withItemAt: temporaryURL)
            } else {
                try FileManager.default.moveItem(at: temporaryURL, to: target)
            }
            // Best-effort: a backup-exclusion failure must not discard a
            // successfully transferred file.
            try? markExcludedFromBackup(target)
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
    private var shards: [Component]
    private var projector: Component?
    private var drafter: Component?
    private let progress: @MainActor (ModelDownloadProgress) -> Void

    init(
        modelBytes: Int64,
        modelTotalBytes: Int64?,
        shards: [(bytesWritten: Int64, totalBytes: Int64?)],
        projectorBytes: Int64,
        projectorTotalBytes: Int64?,
        includesProjector: Bool,
        drafterBytes: Int64,
        drafterTotalBytes: Int64?,
        includesDrafter: Bool,
        progress: @escaping @MainActor (ModelDownloadProgress) -> Void
    ) {
        model = Component(bytesWritten: modelBytes, totalBytes: modelTotalBytes)
        self.shards = shards.map {
            Component(bytesWritten: $0.bytesWritten, totalBytes: $0.totalBytes)
        }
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
        model.bytesWritten = max(model.bytesWritten, update.bytesWritten)
        if update.totalBytes > 0 {
            model.totalBytes = update.totalBytes
        }
        emitCurrent()
    }

    func finishModel(bytes: Int64) {
        model.bytesWritten = max(model.bytesWritten, bytes)
        model.totalBytes = bytes
        emitCurrent()
    }

    func updateShard(_ index: Int, progress update: ModelDownloadProgress) {
        shards[index].bytesWritten = max(shards[index].bytesWritten, update.bytesWritten)
        if update.totalBytes > 0 {
            shards[index].totalBytes = update.totalBytes
        }
        emitCurrent()
    }

    func updateProjector(_ update: ModelDownloadProgress) {
        guard projector != nil else {
            return
        }
        if var current = projector {
            current.bytesWritten = max(current.bytesWritten, update.bytesWritten)
            projector = current
        }
        if update.totalBytes > 0 {
            projector?.totalBytes = update.totalBytes
        }
        emitCurrent()
    }

    func finishProjector(bytes: Int64) {
        guard var current = projector else {
            return
        }
        current.bytesWritten = max(current.bytesWritten, bytes)
        current.totalBytes = bytes
        projector = current
        emitCurrent()
    }

    func updateDrafter(_ update: ModelDownloadProgress) {
        guard drafter != nil else {
            return
        }
        if var current = drafter {
            current.bytesWritten = max(current.bytesWritten, update.bytesWritten)
            drafter = current
        }
        if update.totalBytes > 0 {
            drafter?.totalBytes = update.totalBytes
        }
        emitCurrent()
    }

    func finishDrafter(bytes: Int64) {
        guard var current = drafter else {
            return
        }
        current.bytesWritten = max(current.bytesWritten, bytes)
        current.totalBytes = bytes
        drafter = current
        emitCurrent()
    }

    func emitCurrent() {
        let components = [model, projector, drafter].compactMap(\.self) + shards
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
            "SwiftModelHub-\(UUID().uuidString)-\(request.url?.lastPathComponent ?? "model")"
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
            throw ModelAssetError.invalidResponse
        }
        do {
            let firstResponse = try await withThrowingTaskGroup(of: HTTPURLResponse.self) { group in
                for (index, range) in chunkRanges.enumerated() {
                    group.addTask { [self] in
                        // Release only after a successful acquire: a
                        // cancelled acquire never held a slot.
                        var acquired = false
                        do {
                            try await requestPool.acquire()
                            acquired = true
                            let response = try await downloadChunk(
                                index: index, offset: range.offset, length: range.length)
                            await requestPool.release()
                            return response
                        } catch {
                            if acquired { await requestPool.release() }
                            throw error
                        }
                    }
                }
                var firstResponse: HTTPURLResponse?
                for try await response in group where firstResponse == nil {
                    firstResponse = response
                }
                guard let firstResponse else {
                    throw ModelAssetError.invalidResponse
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
            throw ModelAssetError.invalidResponse
        }
        defer {
            try? fileHandle.close()
        }
        try Task.checkCancellation()
        try fileHandle.seek(toOffset: UInt64(offset))

        let delegate = ChunkDownloadDelegate(
            fileHandle: fileHandle,
            expectedOffset: offset,
            expectedLength: length,
            expectedTotalBytes: totalBytes,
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
    private let expectedOffset: Int64
    private let expectedLength: Int64
    private let expectedTotalBytes: Int64
    private let recordBytes: (Int64) -> Void

    private let lock = NSLock()
    private var continuation: CheckedContinuation<HTTPURLResponse, Error>?
    private var task: URLSessionDataTask?
    private var response: HTTPURLResponse?
    private var writtenBytes: Int64 = 0
    private var isCancelled = false
    private var failure: Error?

    init(
        fileHandle: FileHandle, expectedOffset: Int64, expectedLength: Int64,
        expectedTotalBytes: Int64, recordBytes: @escaping (Int64) -> Void
    ) {
        self.fileHandle = fileHandle
        self.expectedOffset = expectedOffset
        self.expectedLength = expectedLength
        self.expectedTotalBytes = expectedTotalBytes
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
                    continuation.resume(throwing: CancellationError())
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
        // A 206 of the right length but the wrong window would assemble
        // corrupt bytes that only a Hub checksum (if any) would catch.
        // Mismatch (or a missing/oddly-formatted header from a mirror)
        // degrades to the single-stream fallback rather than failing the
        // download outright: chunk length is still enforced below, and
        // verified paths remain checksum-protected.
        guard Self.contentRangeMatches(
            httpResponse.value(forHTTPHeaderField: "Content-Range"),
            offset: expectedOffset, length: expectedLength, totalBytes: expectedTotalBytes)
        else {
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
                throw ModelAssetError.invalidResponse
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
            continuation.resume(throwing: CancellationError())
            return
        }
        if let failure {
            continuation.resume(throwing: failure)
            return
        }
        if let error {
            if (error as? URLError)?.code == .cancelled {
                continuation.resume(throwing: CancellationError())
            } else {
                continuation.resume(throwing: error)
            }
            return
        }

        guard let response else {
            continuation.resume(throwing: ModelAssetError.invalidResponse)
            return
        }
        if writtenBytes != self.expectedLength {
            continuation.resume(throwing: ModelAssetError.invalidResponse)
            return
        }
        continuation.resume(returning: response)
    }

    static func contentRangeMatches(
        _ header: String?, offset: Int64, length: Int64, totalBytes: Int64
    ) -> Bool {
        guard let header, header.hasPrefix("bytes ") else { return false }
        let pieces = header.dropFirst(6).split(separator: "/", omittingEmptySubsequences: false)
        guard pieces.count == 2 else { return false }
        let bounds = pieces[0].split(separator: "-", omittingEmptySubsequences: false)
        guard bounds.count == 2,
            Int64(bounds[0]) == offset,
            Int64(bounds[1]) == offset + length - 1
        else { return false }
        return pieces[1] == "*" || Int64(pieces[1]) == totalBytes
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
                    continuation.resume(throwing: CancellationError())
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
                "SwiftModelHub-\(UUID().uuidString)-\(location.lastPathComponent)")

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
            continuation.resume(throwing: CancellationError())
            return
        }
        if let failure {
            continuation.resume(throwing: failure)
            return
        }
        if let error {
            if (error as? URLError)?.code == .cancelled {
                continuation.resume(throwing: CancellationError())
            } else {
                continuation.resume(throwing: error)
            }
            return
        }

        guard let durableDownloadLocation, let response = task.response else {
            continuation.resume(throwing: ModelAssetError.invalidResponse)
            return
        }

        continuation.resume(returning: (durableDownloadLocation, response))
    }

}

/// Typed download failures. Cancellation is deliberately not a case here:
/// cancelled operations throw `CancellationError` everywhere, so callers
/// need one `is CancellationError` check. HTTP failures carry only a status
/// code and host — never resolved URLs, whose query strings can contain
/// signed-CDN credentials.
public enum ModelAssetError: LocalizedError, Equatable, Sendable {
    case alreadyDownloading(String)
    case duplicateFileTarget
    case invalidRepository(String)
    case invalidRequest(String)
    case invalidResponse
    case missingProjector(String)
    case verificationRequired(String?)
    case httpStatus(code: Int, host: String?)
    case rangeNotSupported
    case invalidSplit

    public var errorDescription: String? {
        switch self {
        case .alreadyDownloading(let id):
            "A download for \(id) is already in progress."
        case .duplicateFileTarget:
            "A download to the same destination is already in progress."
        case .invalidRepository(let repository):
            "Invalid Hugging Face repository: \(repository)."
        case .invalidRequest(let detail):
            detail
        case .invalidResponse:
            "The server returned an unexpected response."
        case .missingProjector(let fileName):
            "The required multimodal projector \(fileName) is unavailable."
        case .verificationRequired(let host):
            "No Hub checksum is available for \(host ?? "this origin"), so the download cannot be verified. Pass an explicit unverified policy only for trusted sources."
        case .httpStatus(let code, let host):
            "HTTP \(code) from \(host ?? "the server")."
        case .rangeNotSupported:
            "The server does not support partial downloads."
        case .invalidSplit:
            "The model shards must have distinct file names."
        }
    }
}
