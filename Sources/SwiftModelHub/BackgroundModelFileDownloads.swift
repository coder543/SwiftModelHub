import Foundation

public enum BackgroundModelFileState: Sendable, Equatable {
  case downloading(Double)
  case verifying, ready
  case failed(String)
}

/// Durable file downloads with concurrent background ranges for large files.
/// The app owns the session ID and directory. Complete files, including reused
/// staging files, must match the supplied HF digest before becoming ready.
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
  private var verifying = Set<String>()
  private var verifiedThisSession = Set<String>()
  private var preparing = Set<String>()
  private var receivedBytes: [DownloadKey: Int64] = [:]
  private var scheduling = false
  private var eventsFinished = false
  private var eventWaiter: CheckedContinuation<Void, Never>?
  private var testingConfiguration: URLSessionConfiguration?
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
    minimumRangeBytes: Int64 = 128 * 1024 * 1024, maximumConcurrentRequests: Int = 10
  )
    throws
  {
    try self.init(identifier: identifier, directory: directory)
    testingConfiguration = configuration
    self.minimumRangeBytes = max(2, minimumRangeBytes)
    self.maximumConcurrentRequests = max(1, maximumConcurrentRequests)
  }

  deinit {
    eventTask?.cancel()
    events.continuation.finish()
  }

  public func fileURL(for id: String) -> URL { directory.appendingPathComponent(id + ".payload") }
  public func expectedBytes(for id: String) -> Int64? { jobs[id]?.bytes }

  public func resume() async {
    let tasks = await session.allTasks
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
          if FileManager.default.fileExists(atPath: incoming(job.id).path) {
            try FileManager.default.removeItem(at: incoming(job.id))
          }
          try FileManager.default.moveItem(at: source, to: incoming(job.id))
          jobs[job.id]?.ready = false
          try save()
          verify(job.id)
        } catch { fail(job.id, message: error.localizedDescription) }
      } else if let error = job.error {
        onChange?(job.id, .failed(error))
      } else if FileManager.default.fileExists(atPath: incoming(job.id).path) {
        verify(job.id)
      } else {
        if let parts = job.parts {
          do {
            for index in parts.indices {
              let staged = DownloadKey(id: job.id, part: index).incoming(in: directory)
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

  public func start(id: String, from url: URL, expectedBytes: Int64, sha256: String? = nil) async throws {
    guard UUID(uuidString: id) != nil, expectedBytes > 0, url.scheme == "https" else {
      throw ModelAssetError.badResponse
    }
    let checksum: ModelFileChecksum
    if let sha256 { checksum = try ModelFileChecksum(sha256: sha256) }
    else {
      guard let resolved = try await ModelFileChecksum.fromHuggingFace(url) else {
        throw ModelDownloadIntegrityError.missingChecksum
      }
      checksum = resolved
    }
    let sha256Value: String
    let gitBlobValue: String?
    switch checksum {
    case .sha256(let value): sha256Value = value; gitBlobValue = nil
    case .gitBlobSHA1(let value): sha256Value = ""; gitBlobValue = value
    }
    guard !verifying.contains(id) else { return }
    if let existing = jobs[id], existing.url == url, existing.sha256 == sha256Value,
      existing.gitBlobSHA1 == gitBlobValue,
      existing.bytes == expectedBytes, existing.error == nil
    {
      await resume()
      return
    }
    let active = await session.allTasks
    guard !active.contains(where: { DownloadKey($0.taskDescription)?.id == id }) else {
      throw ModelAssetError.badResponse
    }
    cleanup(id)
    let job = Job(id: id, url: url, bytes: expectedBytes, sha256: sha256Value, gitBlobSHA1: gitBlobValue)
    jobs[id] = job
    try save()
    onChange?(id, .downloading(0))
    await schedule()
  }

  public func remove(id: String) async throws {
    guard !verifying.contains(id) else { throw ModelAssetError.badResponse }
    jobs[id] = nil
    try save()
    for task in await session.allTasks where DownloadKey(task.taskDescription)?.id == id {
      task.cancel()
    }
    verifiedThisSession.remove(id)
    receivedBytes = receivedBytes.filter { $0.key.id != id }
    cleanup(id)
    await schedule()
  }

  /// Called from the app's public SwiftUI URLSession background task handler.
  /// Complete only after incoming files have been verified and callbacks sent.
  public func waitForBackgroundEvents() async {
    _ = session
    if eventsFinished && verifying.isEmpty {
      eventsFinished = false
      return
    }
    await withCheckedContinuation { eventWaiter = $0 }
  }

  private func enqueue(_ job: Job, key: DownloadKey, part: Part?) {
    eventsFinished = false
    var request = URLRequest(url: job.url, cachePolicy: .reloadIgnoringLocalCacheData)
    if let part {
      request.setValue(
        "bytes=\(part.offset)-\(part.offset + part.length - 1)", forHTTPHeaderField: "Range")
    }
    let task = session.downloadTask(with: request)
    task.taskDescription = key.description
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
    defer { scheduling = false }
    let tasks = await session.allTasks
    let active = tasks.filter { $0.state == .running || $0.state == .suspended }
    let keys = Set(active.compactMap { DownloadKey($0.taskDescription) })
    var slots = max(0, maximumConcurrentRequests - active.count)
    for job in jobs.values.sorted(by: { $0.id < $1.id }) {
      guard !job.ready, job.error == nil, !verifying.contains(job.id) else { continue }
      if FileManager.default.fileExists(atPath: incoming(job.id).path) {
        verify(job.id)
        continue
      }
      // Retain the transport of a full-file request already in progress.
      if keys.contains(.init(id: job.id, part: nil)) { continue }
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
          let key = DownloadKey(id: job.id, part: index)
          if !keys.contains(key), !partExists(job.id, index, length: parts[index].length),
            !FileManager.default.fileExists(atPath: key.incoming(in: directory).path)
          {
            enqueue(job, key: key, part: parts[index])
            slots -= 1
          }
        }
      } else if slots > 0 {
        enqueue(job, key: .init(id: job.id, part: nil), part: nil)
        slots -= 1
      }
    }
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
    guard let current = jobs[job.id], current.error == nil,
      current.url == job.url, current.sha256 == job.sha256, current.gitBlobSHA1 == job.gitBlobSHA1, current.bytes == job.bytes
    else { return }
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
      finishBackgroundHandler()
    }
  }

  private func currentJob(_ key: DownloadKey) -> Job? {
    guard let job = jobs[key.id], !job.ready, job.error == nil else { return nil }
    if let index = key.part {
      guard let parts = job.parts, parts.indices.contains(index) else { return nil }
    } else if job.parts != nil {
      return nil
    }
    return job
  }

  private func received(_ key: DownloadKey, response: DownloadResponse) async {
    let source = key.incoming(in: directory)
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
          guard size == Int(exactly: job.bytes) else {
            throw BackgroundModelDownloadError.sizeMismatch(actual: size, expected: job.bytes)
          }
          jobs[key.id]?.parts = nil
          try save()
          try FileManager.default.moveItem(at: source, to: incoming(key.id))
          for task in await session.allTasks where DownloadKey(task.taskDescription)?.id == key.id {
            task.cancel()
          }
          verify(key.id)
        } else {
          let part = parts[index]
          guard response.matches(part: part, total: job.bytes) else {
            throw BackgroundModelDownloadError.invalidRange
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
        verify(key.id)
      }
    } catch {
      try? FileManager.default.removeItem(at: source)
      fail(key.id, message: error.localizedDescription)
    }
    await schedule()
  }

  private func progress(_ job: Job) -> Double {
    if let parts = job.parts {
      let total = parts.indices.reduce(Int64(0)) { sum, index in
        let length = parts[index].length
        return sum
          + (partExists(job.id, index, length: length)
            ? length : min(length, receivedBytes[.init(id: job.id, part: index)] ?? 0))
      }
      return min(1, Double(total) / Double(job.bytes))
    }
    return min(1, Double(receivedBytes[.init(id: job.id, part: nil)] ?? 0) / Double(job.bytes))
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
    where file.lastPathComponent.hasPrefix(id + ".") {
      if keepingPayload && file.lastPathComponent == id + ".payload" { continue }
      try? FileManager.default.removeItem(at: file)
    }
  }
  private func finishBackgroundHandler() {
    if eventsFinished && verifying.isEmpty {
      eventWaiter?.resume()
      eventWaiter = nil
    }
  }
  private func verify(_ id: String) {
    guard let job = jobs[id], !job.ready, job.error == nil, verifying.insert(id).inserted else {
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
          let size = try source.resourceValues(forKeys: [.fileSizeKey]).fileSize
          guard size == Int(exactly: job.bytes) else {
            throw BackgroundModelDownloadError.sizeMismatch(actual: size, expected: job.bytes)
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
          try save()
          cleanup(id, keepingPayload: true)
          verifiedThisSession.insert(id)
          onChange?(id, .ready)
        }
      } catch { fail(id, message: error.localizedDescription) }
      verifying.remove(id)
      finishBackgroundHandler()
      await schedule()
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
  init(id: String, part: Int?) {
    self.id = id
    self.part = part
  }
  init?(_ description: String?) {
    guard let description else { return nil }
    let pieces = description.split(separator: ".", omittingEmptySubsequences: false)
    guard pieces.count == 1 || pieces.count == 2, UUID(uuidString: String(pieces[0])) != nil else {
      return nil
    }
    id = String(pieces[0])
    if pieces.count == 2 {
      guard let index = Int(pieces[1]), index >= 0 else { return nil }
      part = index
    } else {
      part = nil
    }
  }
  var description: String { part.map { "\(id).\($0)" } ?? id }
  func incoming(in directory: URL) -> URL {
    directory.appendingPathComponent(description + ".incoming")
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
    guard pieces.count == 2, Int64(pieces[1]) == total else { return false }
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
  case invalidRange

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
    case .invalidRange:
      return "The server returned an unexpected byte range. Please retry the model download."
    }
  }
}
