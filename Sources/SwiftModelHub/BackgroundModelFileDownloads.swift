import Foundation

public enum BackgroundModelFileState: Sendable, Equatable {
  case downloading(Double)
  case verifying, ready, cancelled
  case failed(String)
}

/// Durable file downloads with concurrent background ranges for large files.
/// The app owns the session ID and directory. Complete files, including reused
/// staging files, must match the checksum obtained from HF before becoming ready.
@MainActor
public final class BackgroundModelFileDownloads: NSObject {
  fileprivate struct Part: Codable, Sendable {
    let offset: Int64
    let length: Int64
  }
  private struct Job: Codable, Sendable {
    var id: String
    var url: URL
    var bytes: Int64
    var sha256: String
    var gitBlobSHA1: String?
    var error: String?
    var ready = false
    var cancelled: Bool?
    /// Monotonic per-job event generation. Transfer tasks are tagged with
    /// the generation they were enqueued under; events from an older
    /// generation (e.g. completions of tasks cancelled before a resume)
    /// are ignored instead of failing the resumed job.
    var generation: Int?
    var parts: [Part]?
    var rangeChecked: Bool?

    var checksum: ModelFileChecksum {
      get throws {
        if let gitBlobSHA1 {
          guard ModelFileChecksum.validHex(gitBlobSHA1, length: 40) else {
            throw ModelDownloadIntegrityError.invalidChecksum
          }
          return .gitBlobSHA1(gitBlobSHA1)
        }
        return try ModelFileChecksum(sha256: sha256)
      }
    }
  }
  private let directory: URL
  private let sessionIdentifier: String
  private let sharedContainerIdentifier: String?
  private var jobs: [String: Job]
  /// Last generation seen per removed job id (in-process), so a later job
  /// reusing the id never matches stale events from its predecessor.
  private var retiredGenerations: [String: Int] = [:]
  private var verifying = Set<String>()
  private var verifiedThisSession = Set<String>()
  private var preparing = Set<String>()
  private var receivedBytes: [DownloadKey: Int64] = [:]
  private var scheduling = false
  /// Client operations (`start`/`resume`) currently in flight. A waiter
  /// must not return while one is suspended before enqueueing any work
  /// (e.g. inside the metadata HEAD), when no represented work exists yet.
  private var inFlightOperations = 0
  private var eventsFinished = false
  private var eventWaiters: [CheckedContinuation<Void, Never>] = []
  private var testingConfiguration: URLSessionConfiguration?
  /// Internal test seam (set via the testing-configuration initializer);
  /// production resolves Hub metadata over the network.
  var metadataResolver: @MainActor @Sendable (URL) async throws -> ModelFileMetadata? = { url in
    try await ModelFileMetadata.fromHuggingFace(url)
  }
  private var minimumRangeBytes: Int64 = 128 * 1024 * 1024
  private var maximumConcurrentRequests = 10
  private var eventTask: Task<Void, Never>?
  private let events = AsyncStream<DownloadEvent>.makeStream()
  public var onChange: ((String, BackgroundModelFileState) -> Void)?
  private lazy var delegate = DownloadDelegate(directory: directory, events: events.continuation)
  private lazy var session: URLSession = {
    let configuration =
      testingConfiguration ?? URLSessionConfiguration.background(withIdentifier: sessionIdentifier)
    configuration.isDiscretionary = false
    configuration.sharedContainerIdentifier = sharedContainerIdentifier
    configuration.httpMaximumConnectionsPerHost = maximumConcurrentRequests
    configuration.requestCachePolicy = .reloadIgnoringLocalCacheData
    configuration.urlCache = nil
    return URLSession(configuration: configuration, delegate: delegate, delegateQueue: nil)
  }()

  public init(identifier: String, directory: URL, sharedContainerIdentifier: String? = nil) throws {
    self.directory = directory
    self.sessionIdentifier = identifier
    self.sharedContainerIdentifier = sharedContainerIdentifier
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    var excluded = directory
    var values = URLResourceValues()
    values.isExcludedFromBackup = true
    try excluded.setResourceValues(values)
    jobs =
      (try? Data(contentsOf: directory.appendingPathComponent("downloads.json")))
      .flatMap { try? JSONDecoder().decode([String: Job].self, from: $0) } ?? [:]
    retiredGenerations =
      (try? Data(contentsOf: directory.appendingPathComponent("generations.json")))
      .flatMap { try? JSONDecoder().decode([String: Int].self, from: $0) } ?? [:]
    super.init()
    let stream = events.stream
    eventTask = Task { [weak self] in
      // Preserve delegate callback order, including file delivery and the
      // background completion event, rather than scheduling unrelated Tasks.
      for await event in stream { await self?.receive(event) }
    }
  }

  convenience init(
    identifier: String, directory: URL, configuration: URLSessionConfiguration,
    minimumRangeBytes: Int64 = 128 * 1024 * 1024, maximumConcurrentRequests: Int = 10,
    metadataResolver: (@MainActor @Sendable (URL) async throws -> ModelFileMetadata?)? = nil
  )
    throws
  {
    try self.init(identifier: identifier, directory: directory)
    testingConfiguration = configuration
    self.minimumRangeBytes = max(2, minimumRangeBytes)
    self.maximumConcurrentRequests = max(1, maximumConcurrentRequests)
    if let metadataResolver { self.metadataResolver = metadataResolver }
  }

  deinit {
    eventTask?.cancel()
    events.continuation.finish()
  }

  public func fileURL(for id: String) -> URL { directory.appendingPathComponent(id + ".payload") }
  public func expectedBytes(for id: String) -> Int64? { jobs[id]?.bytes }

  public func resume() async {
    inFlightOperations += 1
    defer {
      inFlightOperations -= 1
      Task { [weak self] in await self?.notifyWaitersIfIdle() }
    }
    let tasks = await session.allTasks
    // Live transfers resumed below are still in flight: any finished flag
    // from a previous wake is stale and must not let waiters return early.
    if !tasks.isEmpty { eventsFinished = false }
    for task in tasks {
      if let key = DownloadKey(task.taskDescription) {
        receivedBytes[key] = max(0, task.countOfBytesReceived)
        if task.state == .suspended { task.resume() }
      }
    }
    for job in jobs.values {
      if job.ready {
        guard !verifying.contains(job.id) else { continue }
        if verifiedThisSession.contains(job.id) {
          onChange?(job.id, .ready)
          continue
        }
        do {
          let source = fileURL(for: job.id)
          let staged = incoming(job.id)
          if !FileManager.default.fileExists(atPath: source.path),
            FileManager.default.fileExists(atPath: staged.path)
          {
            // Crashed after the payload was staged for re-verification
            // under the previous ordering (ready flag never cleared).
            // The staged copy is the only one left; keep and verify it.
            jobs[job.id]?.ready = false
            try save()
            verify(job.id)
          } else {
            // Journal intent *before* touching files: a crash after this
            // save but before the move leaves ready=false with the
            // payload intact, and the payload branch below recovers it.
            jobs[job.id]?.ready = false
            try save()
            if FileManager.default.fileExists(atPath: staged.path) {
              try FileManager.default.removeItem(at: staged)
            }
            try FileManager.default.moveItem(at: source, to: staged)
            verify(job.id)
          }
        } catch { fail(job.id, message: error.localizedDescription) }
      } else if job.cancelled == true {
        onChange?(job.id, .cancelled)
      } else if let error = job.error {
        onChange?(job.id, .failed(error))
      } else if FileManager.default.fileExists(atPath: incoming(job.id).path) {
        verify(job.id)
      } else if FileManager.default.fileExists(
        atPath: DownloadKey(id: job.id, part: nil, generation: job.generation ?? 0)
          .incoming(in: directory).path)
      {
        // Crash between the delegate staging a full transfer to its
        // generation-tagged path and received() promoting it: recover
        // the staged bytes instead of re-downloading them.
        do {
          let staged = DownloadKey(id: job.id, part: nil, generation: job.generation ?? 0)
            .incoming(in: directory)
          try FileManager.default.moveItem(at: staged, to: incoming(job.id))
          verify(job.id)
        } catch { fail(job.id, message: error.localizedDescription) }
      } else if !verifying.contains(job.id),
        FileManager.default.fileExists(atPath: fileURL(for: job.id).path)
      {
        // Crash window from the journal-first ordering above: ready was
        // cleared and saved, but the payload was never staged.
        do {
          try FileManager.default.moveItem(
            at: fileURL(for: job.id), to: incoming(job.id))
          verify(job.id)
        } catch { fail(job.id, message: error.localizedDescription) }
      } else {
        // An in-flight verification owns this job's files; promotion
        // here would race its assembly.
        guard !verifying.contains(job.id) else { continue }
        if let parts = job.parts {
          do {
            for index in parts.indices {
              let staged = DownloadKey(id: job.id, part: index, generation: job.generation ?? 0)
                .incoming(in: directory)
              guard FileManager.default.fileExists(atPath: staged.path) else { continue }
              let size = try staged.resourceValues(forKeys: [.fileSizeKey]).fileSize
              if size == Int(exactly: job.bytes) {
                jobs[job.id]?.parts = nil
                try save()
                try FileManager.default.moveItem(at: staged, to: incoming(job.id))
                for task in tasks where DownloadKey(task.taskDescription)?.id == job.id {
                  task.cancel()
                }
                verify(job.id)
                break
              }
              guard size == Int(exactly: parts[index].length) else {
                throw BackgroundModelDownloadError.sizeMismatch(
                  actual: size, expected: parts[index].length)
              }
              try? FileManager.default.removeItem(at: partURL(job.id, index))
              try FileManager.default.moveItem(at: staged, to: partURL(job.id, index))
            }
          } catch { fail(job.id, message: error.localizedDescription) }
        }
        if verifying.contains(job.id) || jobs[job.id]?.error != nil { continue }
        onChange?(job.id, .downloading(progress(job)))
      }
    }
    await schedule()
  }

  /// Starts (or re-attaches to) a background download. `id` must be a UUID
  /// string — it names the job's on-disk files — and `url` must be an HTTPS
  /// Hugging Face `/resolve/` URL, whose Hub metadata supplies the digest
  /// every completed file is verified against before becoming ready.
  public func start(id: String, from url: URL) async throws {
    inFlightOperations += 1
    defer {
      inFlightOperations -= 1
      Task { [weak self] in await self?.notifyWaitersIfIdle() }
    }
    guard UUID(uuidString: id) != nil else {
      throw ModelAssetError.invalidRequest("Background download id must be a UUID string.")
    }
    guard url.scheme == "https" else {
      throw ModelAssetError.invalidRequest("Background downloads require an HTTPS URL.")
    }
    guard ModelFileChecksum.isHubResolveURL(url) else {
      throw ModelAssetError.invalidRequest(
        "Background downloads require a Hugging Face /resolve/ URL.")
    }
    // Re-starting an identical job whose revision is pinned to an
    // immutable commit SHA (or which already completed) needs no network:
    // relaunch resumes it, clearing any cancellation so retained parts are
    // reused. Mutable refs (`main`, branches, tags) fall through to the
    // HEAD comparison below so an upstream move is detected.
    if let existing = jobs[id], existing.url == url, existing.error == nil,
      !verifying.contains(id), Self.isPinnedRevision(url) || existing.ready
    {
      if existing.cancelled == true {
        jobs[id]?.cancelled = nil
        try save()
      }
      await resume()
      return
    }
    let metadata: ModelFileMetadata?
    do {
      metadata = try await metadataResolver(url)
    } catch let error as URLError where error.code == .cancelled {
      throw CancellationError()
    }
    guard let metadata else {
      throw ModelDownloadIntegrityError.missingChecksum
    }
    let sha256Value: String
    let gitBlobValue: String?
    switch metadata.checksum {
    case .sha256(let value):
      sha256Value = value
      gitBlobValue = nil
    case .gitBlobSHA1(let value):
      sha256Value = ""
      gitBlobValue = value
    }
    // Used only to plan ranges and report progress, never to verify the file.
    let transferBytes = metadata.sizeBytes ?? 0
    guard !verifying.contains(id) else {
      throw ModelAssetError.alreadyDownloading(id)
    }
    if let existing = jobs[id], existing.url == url, existing.sha256 == sha256Value,
      existing.gitBlobSHA1 == gitBlobValue, existing.error == nil
    {
      // Identical job (including a cancelled one): resume in place so
      // downloaded parts are retained instead of being cleaned up below.
      if existing.cancelled == true {
        jobs[id]?.cancelled = nil
        try save()
      }
      await resume()
      return
    }
    let active = await session.allTasks
    guard !active.contains(where: { DownloadKey($0.taskDescription)?.id == id }) else {
      throw ModelAssetError.alreadyDownloading(id)
    }
    // An existing legacy job (generation nil, effective 0) counts as 0,
    // so its replacement is generation 1 and stale gen-0 events miss it.
    let generationBase = jobs[id].map { $0.generation ?? 0 } ?? retiredGenerations[id] ?? -1
    let generation = generationBase &+ 1
    cleanup(id)
    let job = Job(
      id: id, url: url, bytes: transferBytes, sha256: sha256Value, gitBlobSHA1: gitBlobValue,
      generation: generation)
    jobs[id] = job
    retiredGenerations[id] = generation
    do {
      try save()
      try saveRetiredGenerations()
    } catch {
      // A persistence failure must not strand the installed job
      // unscheduled behind a thrown error.
      await schedule()
      throw error
    }
    onChange?(id, .downloading(0))
    await schedule()
  }

  /// Cancels a job's transfers but keeps its record and downloaded parts,
  /// so a later `start(id:from:)` with the same URL resumes cheaply.
  /// (`remove(id:)` deletes the job and its files entirely.)
  public func cancel(id: String) async throws {
    guard let job = jobs[id] else {
      throw ModelAssetError.invalidRequest("Unknown background download id.")
    }
    guard !job.ready else {
      throw ModelAssetError.invalidRequest(
        "Cannot cancel a download that is already complete; use remove(id:) to delete it.")
    }
    guard !verifying.contains(id) else {
      throw ModelAssetError.invalidRequest(
        "Cannot cancel a download while it is being verified.")
    }
    // Bump the generation first: completions from the tasks cancelled
    // below carry the old generation and are ignored even after a later
    // resume clears `cancelled`.
    var updated = job
    updated.cancelled = true
    updated.error = nil
    updated.generation = (updated.generation ?? 0) &+ 1
    jobs[id] = updated
    do {
      try save()
    } catch {
      jobs[id] = job
      throw error
    }
    for task in await session.allTasks where DownloadKey(task.taskDescription)?.id == id {
      task.cancel()
    }
    receivedBytes = receivedBytes.filter { $0.key.id != id }
    onChange?(id, .cancelled)
    await notifyWaitersIfIdle()
  }

  /// A `/resolve/<40-hex-sha>/` URL names immutable bytes, so re-attaching
  /// to its job never needs digest revalidation.
  private static func isPinnedRevision(_ url: URL) -> Bool {
    guard let resolve = url.pathComponents.firstIndex(of: "resolve"),
      url.pathComponents.count > resolve + 1
    else { return false }
    return ModelFileChecksum.validHex(url.pathComponents[resolve + 1], length: 40)
  }

  /// Test seam: drives the same state transition as the system finishing
  /// background events, without a real background session.
  func simulateBackgroundEventsFinishedForTesting() {
    eventsFinished = true
    Task { await notifyWaitersIfIdle() }
  }

  public func remove(id: String) async throws {
    guard !verifying.contains(id) else {
      throw ModelAssetError.invalidRequest(
        "Cannot remove a download while it is being verified.")
    }
    if let removed = jobs[id] {
      retiredGenerations[id] = removed.generation ?? 0
      try saveRetiredGenerations()
    }
    jobs[id] = nil
    try save()
    for task in await session.allTasks where DownloadKey(task.taskDescription)?.id == id {
      task.cancel()
    }
    verifiedThisSession.remove(id)
    receivedBytes = receivedBytes.filter { $0.key.id != id }
    cleanup(id)
    await schedule()
    await notifyWaitersIfIdle()
  }

  private func saveRetiredGenerations() throws {
    try JSONEncoder().encode(retiredGenerations).write(
      to: directory.appendingPathComponent("generations.json"), options: .atomic)
  }

  /// Called from the app's public SwiftUI URLSession background task handler.
  /// Complete only after incoming files have been verified and callbacks sent.
  /// Any number of concurrent callers may wait; all are resumed together.
  public func waitForBackgroundEvents() async {
    _ = session
    // Level-based, not consumptive: once events have finished and no work
    // remains in flight (verifying, preparing ranges, or live session
    // tasks from a prior wake), every caller returns at once. Checking
    // live tasks covers the second-wake case where the finished flag is
    // still set from the previous cycle while transfers are running.
    while true {
      let hasLiveTasks = !(await session.allTasks.isEmpty)
      if eventsFinished && verifying.isEmpty && preparing.isEmpty && !scheduling
        && inFlightOperations == 0 && !hasLiveTasks
      {
        return
      }
      await withCheckedContinuation { eventWaiters.append($0) }
    }
  }

  private func enqueue(_ job: Job, key: DownloadKey, part: Part?) {
    eventsFinished = false
    var request = URLRequest(url: job.url, cachePolicy: .reloadIgnoringLocalCacheData)
    if let part {
      request.setValue(
        "bytes=\(part.offset)-\(part.offset + part.length - 1)", forHTTPHeaderField: "Range")
    }
    let task = session.downloadTask(with: request)
    task.taskDescription = key.taskDescription
    receivedBytes[key] = 0
    task.resume()
  }

  private func incoming(_ id: String) -> URL { directory.appendingPathComponent(id + ".incoming") }
  private func save() throws {
    try JSONEncoder().encode(jobs).write(
      to: directory.appendingPathComponent("downloads.json"), options: .atomic)
  }
  private func schedule() async {
    guard !scheduling else { return }
    scheduling = true
    let tasks = await session.allTasks
    let active = tasks.filter { $0.state == .running || $0.state == .suspended }
    let keys = Set(active.compactMap { DownloadKey($0.taskDescription) })
    var slots = max(0, maximumConcurrentRequests - active.count)
    for job in jobs.values.sorted(by: { $0.id < $1.id }) {
      guard !job.ready, job.error == nil, job.cancelled != true, !verifying.contains(job.id)
      else { continue }
      if FileManager.default.fileExists(atPath: incoming(job.id).path) {
        verify(job.id)
        continue
      }
      // Retain the transport of a full-file request already in progress.
      if keys.contains(.init(id: job.id, part: nil, generation: job.generation ?? 0)) {
        continue
      }
      if job.rangeChecked != true, job.parts == nil {
        guard preparing.insert(job.id).inserted else { continue }
        Task { await prepare(job) }
        continue
      }
      if let parts = job.parts {
        if parts.indices.allSatisfy({ partExists(job.id, $0, length: parts[$0].length) }) {
          verify(job.id)
          continue
        }
        for index in parts.indices {
          guard slots > 0 else { break }
          let key = DownloadKey(id: job.id, part: index, generation: job.generation ?? 0)
          if !keys.contains(key), !partExists(job.id, index, length: parts[index].length),
            !FileManager.default.fileExists(atPath: key.incoming(in: directory).path)
          {
            enqueue(job, key: key, part: parts[index])
            slots -= 1
          }
        }
      } else if slots > 0 {
        enqueue(
          job, key: .init(id: job.id, part: nil, generation: job.generation ?? 0), part: nil)
        slots -= 1
      }
    }
    scheduling = false
    await notifyWaitersIfIdle()
  }

  private func prepare(_ job: Job) async {
    var parts: [Part]?
    if job.bytes >= minimumRangeBytes, maximumConcurrentRequests > 1, await supportsRanges(job) {
      let count = min(
        maximumConcurrentRequests, Int((job.bytes - 1) / max(1, minimumRangeBytes / 2) + 1))
      let length = job.bytes / Int64(count)
      parts = (0..<count).map { index in
        let offset = Int64(index) * length
        return Part(offset: offset, length: index == count - 1 ? job.bytes - offset : length)
      }
    }
    preparing.remove(job.id)
    guard let current = jobs[job.id], current.error == nil, current.cancelled != true,
      (current.generation ?? 0) == (job.generation ?? 0),
      current.url == job.url, current.sha256 == job.sha256, current.gitBlobSHA1 == job.gitBlobSHA1, current.bytes == job.bytes
    else {
      // The job was cancelled, removed, or replaced while probing. The
      // replacement (if any) was skipped by schedule() because this probe
      // held `preparing`; reschedule now so it gets tasks, and wake any
      // waiters if the system is now idle (e.g. plain cancel-during-probe).
      await schedule()
      await notifyWaitersIfIdle()
      return
    }
    jobs[job.id]?.parts = parts
    jobs[job.id]?.rangeChecked = true
    do { try save() } catch { fail(job.id, message: error.localizedDescription) }
    await schedule()
  }

  private func supportsRanges(_ job: Job) async -> Bool {
    let probe = URLSession(configuration: testingConfiguration ?? .ephemeral)
    defer { probe.invalidateAndCancel() }
    var request = URLRequest(url: job.url, cachePolicy: .reloadIgnoringLocalCacheData)
    request.httpMethod = "HEAD"
    request.timeoutInterval = 30
    guard let (_, response) = try? await probe.data(for: request),
      let response = response as? HTTPURLResponse, response.statusCode == 200,
      response.expectedContentLength == job.bytes,
      response.value(forHTTPHeaderField: "Accept-Ranges")?.lowercased() == "bytes"
    else { return false }
    return true
  }

  private func receive(_ event: DownloadEvent) async {
    switch event {
    case .progress(let key, let bytes):
      guard let job = currentJob(key), !verifying.contains(key.id) else { return }
      receivedBytes[key] = max(0, bytes)
      onChange?(key.id, .downloading(progress(job)))
    case .file(let key, let response):
      await received(key, response: response)
    case .completed(let key, let error):
      if let error, currentJob(key) != nil, !verifying.contains(key.id) {
        fail(key.id, message: error)
      }
      await schedule()
    case .finished:
      eventsFinished = true
      await notifyWaitersIfIdle()
    }
  }

  private func currentJob(_ key: DownloadKey) -> Job? {
    guard let job = jobs[key.id], !job.ready, job.error == nil, job.cancelled != true,
      (job.generation ?? 0) == key.generation
    else { return nil }
    if let index = key.part {
      guard let parts = job.parts, parts.indices.contains(index) else { return nil }
    } else if job.parts != nil {
      return nil
    }
    return job
  }

  private func received(_ key: DownloadKey, response: DownloadResponse) async {
    let source = key.incoming(in: directory)
    // A sibling part landing while verification is assembling/hashing
    // must not touch the incoming file being read; drop it and let the
    // post-verification schedule re-fetch anything actually missing.
    guard !verifying.contains(key.id) else {
      try? FileManager.default.removeItem(at: source)
      return
    }
    guard let job = currentJob(key) else {
      try? FileManager.default.removeItem(at: source)
      return
    }
    do {
      if let index = key.part, let parts = job.parts,
        !FileManager.default.fileExists(atPath: source.path),
        partExists(key.id, index, length: parts[index].length)
      {
        await schedule()
        return
      }
      guard response.status == 200 || response.status == 206 else {
        throw BackgroundModelDownloadError.response(response)
      }
      if let index = key.part, let parts = job.parts {
        let size = try source.resourceValues(forKeys: [.fileSizeKey]).fileSize
        if response.status == 200 {
          // Advertised range support is advisory. A full 200 response can
          // replace all parts, but must still pass the full-file digest.
          jobs[key.id]?.parts = nil
          try save()
          let canonical = incoming(key.id)
          if FileManager.default.fileExists(atPath: canonical.path) {
            try FileManager.default.removeItem(at: canonical)
          }
          try FileManager.default.moveItem(at: source, to: canonical)
          for task in await session.allTasks where DownloadKey(task.taskDescription)?.id == key.id {
            task.cancel()
          }
          // The job may have been replaced while suspended above; only
          // verify if this generation is still the live one.
          guard let current = jobs[key.id], (current.generation ?? 0) == key.generation,
            current.error == nil, current.cancelled != true
          else {
            await schedule()
            return
          }
          verify(key.id)
        } else {
          let part = parts[index]
          guard response.matches(part: part, total: job.bytes) else {
            // Range framing disagrees with the plan (mirrors do this):
            // abandon parts and fall back to one full transfer, mirroring
            // the foreground path. The full-file digest still gates ready.
            jobs[key.id]?.parts = nil
            jobs[key.id]?.rangeChecked = true
            try save()
            for task in await session.allTasks
            where DownloadKey(task.taskDescription)?.id == key.id {
              task.cancel()
            }
            await schedule()
            return
          }
          guard size == Int(exactly: part.length) else {
            throw BackgroundModelDownloadError.sizeMismatch(actual: size, expected: part.length)
          }
          let destination = partURL(key.id, index)
          try? FileManager.default.removeItem(at: destination)
          try FileManager.default.moveItem(at: source, to: destination)
          receivedBytes[key] = part.length
          onChange?(key.id, .downloading(progress(job)))
        }
      } else {
        // Promote generation-tagged staging to the canonical incoming
        // path verify() reads (no-op for generation 0).
        let canonical = incoming(key.id)
        if source != canonical {
          if FileManager.default.fileExists(atPath: canonical.path) {
            try FileManager.default.removeItem(at: canonical)
          }
          try FileManager.default.moveItem(at: source, to: canonical)
        }
        verify(key.id)
      }
    } catch {
      try? FileManager.default.removeItem(at: source)
      fail(key.id, message: error.localizedDescription)
    }
    await schedule()
  }

  private func progress(_ job: Job) -> Double {
    guard job.bytes > 0 else { return 0 }
    if let parts = job.parts {
      let total = parts.indices.reduce(Int64(0)) { sum, index in
        let length = parts[index].length
        return sum
          + (partExists(job.id, index, length: length)
            ? length
            : min(
              length,
              receivedBytes[.init(id: job.id, part: index, generation: job.generation ?? 0)]
                ?? 0))
      }
      return min(1, Double(total) / Double(job.bytes))
    }
    return min(
      1,
      Double(
        receivedBytes[.init(id: job.id, part: nil, generation: job.generation ?? 0)] ?? 0)
        / Double(job.bytes))
  }

  private func partURL(_ id: String, _ index: Int) -> URL {
    directory.appendingPathComponent("\(id).\(index).part")
  }
  private func partExists(_ id: String, _ index: Int, length: Int64) -> Bool {
    (try? partURL(id, index).resourceValues(forKeys: [.fileSizeKey]).fileSize)
      == Int(exactly: length)
  }
  private func cleanup(_ id: String, keepingPayload: Bool = false) {
    for file
      in (try? FileManager.default.contentsOfDirectory(
        at: directory, includingPropertiesForKeys: nil)) ?? []
    where file.lastPathComponent.hasPrefix(id + ".")
      || file.lastPathComponent.hasPrefix(id + "#") {
      if keepingPayload && file.lastPathComponent == id + ".payload" { continue }
      try? FileManager.default.removeItem(at: file)
    }
  }
  /// Central idle notification: wakes every parked waiter exactly when
  /// the system is quiescent — nothing verifying, preparing, scheduling,
  /// or live in the session. Called at every quiescence transition
  /// (schedule end, prepare exit, verify completion, finish event,
  /// cancel/remove) so no exit path can strand a waiter or a replacement
  /// job whose scheduling was skipped while a probe was in flight.
  private func notifyWaitersIfIdle() async {
    guard verifying.isEmpty, preparing.isEmpty, !scheduling, inFlightOperations == 0
    else { return }
    guard await session.allTasks.isEmpty else { return }
    // Recheck after the suspension: work may have been inserted meanwhile.
    guard verifying.isEmpty, preparing.isEmpty, !scheduling, inFlightOperations == 0
    else { return }
    eventsFinished = true
    let waiters = eventWaiters
    eventWaiters = []
    for waiter in waiters { waiter.resume() }
  }
  private func verify(_ id: String) {
    guard let job = jobs[id], !job.ready, job.error == nil, job.cancelled != true,
      verifying.insert(id).inserted
    else {
      return
    }
    onChange?(id, .verifying)
    let source = incoming(id)
    let target = fileURL(for: id)
    let root = directory
    Task {
      do {
        try await Task.detached {
          if !FileManager.default.fileExists(atPath: source.path), let parts = job.parts {
            let assembly = root.appendingPathComponent(id + ".assembling")
            guard FileManager.default.createFile(atPath: assembly.path, contents: nil) else {
              throw CocoaError(.fileWriteUnknown)
            }
            do {
              let output = try FileHandle(forWritingTo: assembly)
              defer { try? output.close() }
              for index in parts.indices {
                let input = try FileHandle(
                  forReadingFrom: root.appendingPathComponent("\(id).\(index).part"))
                do {
                  defer { try? input.close() }
                  while true {
                    // FileHandle's bridged buffers are autoreleased. A detached
                    // task does not drain them between reads, so without a pool
                    // the entire assembled model can remain resident on Watch.
                    let copied = try autoreleasepool {
                      try Task.checkCancellation()
                      guard let buffer = try input.read(upToCount: 64 * 1024), !buffer.isEmpty else {
                        return false
                      }
                      try output.write(contentsOf: buffer)
                      return true
                    }
                    if !copied { break }
                  }
                }
              }
            }
            try FileManager.default.moveItem(at: assembly, to: source)
          }
          try job.checksum.verify(source)
          if FileManager.default.fileExists(atPath: target.path) {
            try FileManager.default.removeItem(at: target)
          }
          try FileManager.default.moveItem(at: source, to: target)
        }.value
        if jobs[id] != nil {
          jobs[id]?.ready = true
          jobs[id]?.error = nil
          jobs[id]?.cancelled = nil
          try save()
          cleanup(id, keepingPayload: true)
          verifiedThisSession.insert(id)
          onChange?(id, .ready)
        }
      } catch { fail(id, message: error.localizedDescription) }
      verifying.remove(id)
      await schedule()
      await notifyWaitersIfIdle()
    }
  }
  private func fail(_ id: String, message: String) {
    guard jobs[id] != nil else { return }
    jobs[id]?.error = message
    jobs[id]?.ready = false
    try? save()
    onChange?(id, .failed(message))
    Task {
      for task in await session.allTasks where DownloadKey(task.taskDescription)?.id == id {
        task.cancel()
      }
      await schedule()
    }
  }
}

private final class DownloadDelegate: NSObject, URLSessionDownloadDelegate, Sendable {
  let directory: URL
  let events: AsyncStream<DownloadEvent>.Continuation
  init(directory: URL, events: AsyncStream<DownloadEvent>.Continuation) {
    self.directory = directory
    self.events = events
  }
  func urlSession(
    _ session: URLSession, downloadTask: URLSessionDownloadTask,
    didFinishDownloadingTo location: URL
  ) {
    guard let key = DownloadKey(downloadTask.taskDescription) else { return }
    do {
      let response = DownloadResponse(downloadTask)
      guard response.status == 200 || response.status == 206 else {
        throw BackgroundModelDownloadError.response(response)
      }
      let target = key.incoming(in: directory)
      if FileManager.default.fileExists(atPath: target.path) {
        try FileManager.default.removeItem(at: target)
      }
      // The delegate's temporary file is valid only until this call returns.
      try FileManager.default.moveItem(at: location, to: target)
      events.yield(.file(key, response))
    } catch {
      events.yield(.completed(key, error.localizedDescription))
    }
  }
  func urlSession(
    _ session: URLSession, downloadTask: URLSessionDownloadTask, didWriteData bytesWritten: Int64,
    totalBytesWritten: Int64, totalBytesExpectedToWrite: Int64
  ) {
    guard let key = DownloadKey(downloadTask.taskDescription) else { return }
    events.yield(.progress(key, totalBytesWritten))
  }
  func urlSession(
    _ session: URLSession, task: URLSessionTask, didCompleteWithError error: (any Error)?
  ) {
    guard let key = DownloadKey(task.taskDescription) else { return }
    let message = error.map { error in
      let detail = error as NSError
      return "Model download failed after \(max(0, task.countOfBytesReceived)) bytes: "
        + "\(detail.localizedDescription) (\(detail.domain), code \(detail.code))."
    }
    events.yield(.completed(key, message))
  }
  func urlSessionDidFinishEvents(forBackgroundURLSession session: URLSession) {
    events.yield(.finished)
  }
}

private struct DownloadKey: Hashable, Sendable {
  let id: String
  let part: Int?
  let generation: Int
  init(id: String, part: Int?, generation: Int = 0) {
    self.id = id
    self.part = part
    self.generation = generation
  }
  init?(_ description: String?) {
    guard let description else { return nil }
    var generation = 0
    var base = description
    if let hashIndex = description.lastIndex(of: "#") {
      guard let parsed = Int(description[description.index(after: hashIndex)...]) else {
        return nil
      }
      generation = parsed
      base = String(description[..<hashIndex])
    }
    let pieces = base.split(separator: ".", omittingEmptySubsequences: false)
    guard pieces.count == 1 || pieces.count == 2, UUID(uuidString: String(pieces[0])) != nil else {
      return nil
    }
    id = String(pieces[0])
    self.generation = generation
    if pieces.count == 2 {
      guard let index = Int(pieces[1]), index >= 0 else { return nil }
      part = index
    } else {
      part = nil
    }
  }
  /// Filename stem (without generation) for staged files; `incoming(in:)`
  /// appends the generation tag when generation > 0.
  var description: String { part.map { "\(id).\($0)" } ?? id }
  /// `taskDescription` payload: filename stem plus `#<generation>` so
  /// events can be matched to the job generation that enqueued them.
  /// Pre-generation descriptions parse as generation 0.
  var taskDescription: String { "\(description)#\(generation)" }
  func incoming(in directory: URL) -> URL {
    // Generation-tagged staging names keep a stale generation's delivery
    // from overwriting/deleting the current generation's staged file.
    // Generation 0 keeps the legacy filename exactly.
    let stem = generation > 0 ? "\(description)#\(generation)" : description
    return directory.appendingPathComponent(stem + ".incoming")
  }
}

private struct DownloadResponse: Sendable {
  let status: Int?
  let host: String?
  let contentRange: String?
  let received: Int64
  init(_ task: URLSessionTask) {
    let response = task.response as? HTTPURLResponse
    status = response?.statusCode
    host = response?.url?.host
    contentRange = response?.value(forHTTPHeaderField: "Content-Range")
    received = max(0, task.countOfBytesReceived)
  }
  func matches(part: BackgroundModelFileDownloads.Part, total: Int64) -> Bool {
    guard let contentRange, contentRange.hasPrefix("bytes ") else { return false }
    let pieces = contentRange.dropFirst(6).split(separator: "/")
    guard pieces.count == 2, pieces[1] == "*" || Int64(pieces[1]) == total else { return false }
    let bounds = pieces[0].split(separator: "-")
    guard bounds.count == 2, let start = Int64(bounds[0]), let end = Int64(bounds[1]) else {
      return false
    }
    // Resume can change the response start, but the completed file must still
    // have the original part length and correct end and object size.
    return start >= part.offset && start <= end && end == part.offset + part.length - 1
  }
}

private enum DownloadEvent: Sendable {
  case progress(DownloadKey, Int64)
  case file(DownloadKey, DownloadResponse)
  case completed(DownloadKey, String?)
  case finished
}

private enum BackgroundModelDownloadError: LocalizedError {
  case response(DownloadResponse)
  case sizeMismatch(actual: Int?, expected: Int64)

  var errorDescription: String? {
    switch self {
    case .response(let response):
      let source = response.host.map { " from \($0)" } ?? ""
      let detail =
        response.status.map { "HTTP \($0) (\(HTTPURLResponse.localizedString(forStatusCode: $0)))" }
        ?? "no HTTP response"
      // Do not include redirected URLs: their query strings can contain CDN credentials.
      return
        "Model download received \(detail)\(source) after \(response.received) bytes. Please retry."
    case .sizeMismatch(let actual, let expected):
      return "Model download is incomplete: expected \(expected) bytes, received "
        + (actual.map(String.init) ?? "an unknown number of") + " bytes. Please retry."
    }
  }
}
