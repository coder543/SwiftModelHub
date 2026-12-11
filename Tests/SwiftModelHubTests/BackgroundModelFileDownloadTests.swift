import CryptoKit
import Darwin
import Foundation
import Testing

@testable import SwiftModelHub

@MainActor
struct BackgroundModelFileDownloadTests {
  @Test(arguments: ["parallel", "no-ranges", "ignored-ranges", "wrong-range"])
  func rangesReassembleOrFallBackWithoutChangingTheFile(transport: String) async throws {
    let payload = Data((0..<32768).map { UInt8($0 % 251) })
    let server = LocalRangeHTTPServer(payload: payload)
    server.advertisesRanges = transport != "no-ranges"
    server.honorsRanges = transport != "ignored-ranges"
    server.corruptRangeHeaders = transport == "wrong-range"
    let url = try server.start()
    defer { server.stop() }
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: root) }
    let id = UUID().uuidString
    try saveJob(id: id, url: url, payload: payload, root: root)
    let downloads = try BackgroundModelFileDownloads(
      identifier: UUID().uuidString, directory: root, configuration: .ephemeral,
      minimumRangeBytes: 16384)
    var state: BackgroundModelFileState?
    var progress: [Double] = []
    downloads.onChange = { _, value in
      state = value
      if case .downloading(let fraction) = value { progress.append(fraction) }
    }
    await downloads.resume()
    for _ in 0..<500 {
      if state == .ready { break }
      if case .failed = state { break }
      try await Task.sleep(for: .milliseconds(10))
    }
    if transport == "wrong-range" {
      // A mismatched Content-Range abandons parts and falls back to one
      // full transfer (mirroring the foreground path); the full-file
      // digest still gates readiness.
      #expect(state == .ready)
      #expect(try Data(contentsOf: downloads.fileURL(for: id)) == payload)
    } else {
      #expect(state == .ready)
      #expect(try Data(contentsOf: downloads.fileURL(for: id)) == payload)
      #expect(progress.allSatisfy { (0...1).contains($0) })
      if transport == "parallel" { #expect(server.rangeRequestCount == 4) }
      if transport == "no-ranges" { #expect(server.getRequestCount == 1) }
      let files = try FileManager.default.contentsOfDirectory(atPath: root.path)
      #expect(files.sorted() == ["downloads.json", id + ".payload"].sorted())
    }
  }

  @Test(arguments: ["part", "incoming", "corrupt"])
  func relaunchReusesCompletedRangesAndDownloadsOnlyMissingOnes(extensionName: String) async throws
  {
    let payload = Data((0..<32768).map { UInt8($0 % 251) })
    let server = LocalRangeHTTPServer(payload: payload)
    let url = try server.start()
    defer { server.stop() }
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: root) }
    let id = UUID().uuidString
    let parts = (0..<4).map { ["offset": $0 * 8192, "length": 8192] }
    try saveJob(id: id, url: url, payload: payload, root: root, parts: parts)
    let initialPart =
      extensionName == "corrupt"
      ? Data(repeating: 0, count: 8192) : Data(payload.prefix(8192))
    try initialPart.write(
      to: root.appendingPathComponent(
        "\(id).0.\(extensionName == "corrupt" ? "part" : extensionName)"))
    // A killed process may leave an unfinished assembly. Recreate it from the
    // completed parts rather than mistaking it for a complete incoming file.
    try Data("interrupted assembly".utf8).write(to: root.appendingPathComponent(id + ".assembling"))
    let downloads = try BackgroundModelFileDownloads(
      identifier: UUID().uuidString, directory: root, configuration: .ephemeral)
    var state: BackgroundModelFileState?
    downloads.onChange = { _, value in state = value }
    await downloads.resume()
    for _ in 0..<500 {
      if state == .ready { break }
      if case .failed = state { break }
      try await Task.sleep(for: .milliseconds(10))
    }
    if extensionName == "corrupt" {
      guard case .failed(let message) = state else {
        Issue.record("Corrupt range reused")
        return
      }
      #expect(message.lowercased().contains("checksum"))
      #expect(!FileManager.default.fileExists(atPath: downloads.fileURL(for: id).path))
    } else {
      #expect(state == .ready)
      #expect(try Data(contentsOf: downloads.fileURL(for: id)) == payload)
    }
    #expect(server.rangeRequestCount == 3)
  }

  @Test(.timeLimit(.minutes(1)))
  func assemblingLargeCompletedRangesKeepsMemoryBounded() async throws {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: root) }
    let id = UUID().uuidString
    let block = Data(repeating: 42, count: 64 * 1024)
    let blocksPerPart = 1024
    let length = blocksPerPart * block.count
    var hash = SHA256()
    for index in 0..<2 {
      let file = root.appendingPathComponent("\(id).\(index).part")
      #expect(FileManager.default.createFile(atPath: file.path, contents: nil))
      let output = try FileHandle(forWritingTo: file)
      defer { try? output.close() }
      for _ in 0..<blocksPerPart {
        try output.write(contentsOf: block)
        hash.update(data: block)
      }
    }
    let job: [String: Any] = [
      "id": id, "url": "https://example.invalid/model", "bytes": 2 * length,
      "sha256": hash.finalize().map { String(format: "%02x", $0) }.joined(),
      "ready": false, "rangeChecked": true,
      "parts": [["offset": 0, "length": length], ["offset": length, "length": length]],
    ]
    try JSONSerialization.data(withJSONObject: [id: job]).write(
      to: root.appendingPathComponent("downloads.json"))
    // A relaunch must replace an interrupted assembly without fetching its
    // already completed ranges again or retaining the file in memory.
    try Data("interrupted".utf8).write(to: root.appendingPathComponent(id + ".assembling"))
    let downloads = try BackgroundModelFileDownloads(
      identifier: UUID().uuidString, directory: root, configuration: .ephemeral)
    var state: BackgroundModelFileState?
    downloads.onChange = { _, value in state = value }
    let initial = try physicalFootprint()
    var peak = initial
    await downloads.resume()
    for _ in 0..<5000 {
      peak = max(peak, try physicalFootprint())
      if state == .ready { break }
      if case .failed = state { break }
      try await Task.sleep(for: .milliseconds(1))
    }
    #expect(state == .ready)
    #expect(peak - initial < 48 * 1024 * 1024,
      "Assembly retained \((peak - initial) / 1024 / 1024) MiB for a 128 MiB file")
    #expect(try downloads.fileURL(for: id).resourceValues(forKeys: [.fileSizeKey]).fileSize == 2 * length)
    let files = try FileManager.default.contentsOfDirectory(atPath: root.path)
    #expect(files.sorted() == ["downloads.json", id + ".payload"].sorted())
  }

  @Test(arguments: [false, true])
  func gitBlobMetadataVerifiesReusedFiles(corrupt: Bool) async throws {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: root) }
    let id = UUID().uuidString
    // SHA-1 of the Git blob header plus abc; plain SHA-1 of abc is different.
    let job: [String: Any] = ["id": id, "url": "https://example.invalid/model", "bytes": 3,
      "sha256": "", "gitBlobSHA1": "f2ba8f84ab5c1bce84a7b441cb1959cfc7093b7f", "ready": true]
    try JSONSerialization.data(withJSONObject: [id: job]).write(to: root.appendingPathComponent("downloads.json"))
    try Data((corrupt ? "bad" : "abc").utf8).write(to: root.appendingPathComponent(id + ".payload"))
    let downloads = try BackgroundModelFileDownloads(identifier: UUID().uuidString,
      directory: root, configuration: .ephemeral)
    var state: BackgroundModelFileState?
    downloads.onChange = { _, value in state = value }
    await downloads.resume()
    for _ in 0..<300 {
      if state == .ready { break }
      if case .failed = state { break }
      try await Task.sleep(for: .milliseconds(10))
    }
    if corrupt {
      guard case .failed(let message) = state else { Issue.record("Corrupt Git blob accepted"); return }
      #expect(message.lowercased().contains("checksum"))
    } else { #expect(state == .ready) }
  }

  private func physicalFootprint() throws -> UInt64 {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(
      MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
    let result = withUnsafeMutablePointer(to: &info) {
      $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
        task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
      }
    }
    guard result == KERN_SUCCESS else { throw CocoaError(.fileReadUnknown) }
    return info.phys_footprint
  }

  @Test(.timeLimit(.minutes(1)))
  func filesShareConcurrentRequestSlotsAndRemovalReleasesThem() async throws {
    let payload = Data(repeating: 42, count: 32768)
    let server = LocalRangeHTTPServer(payload: payload)
    server.holdsGetResponses = true
    let (requests, signal) = AsyncStream<Void>.makeStream()
    server.onGetRequest = { signal.yield(()) }
    let url = try server.start()
    defer {
      server.stop()
      signal.finish()
    }
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: root) }
    let ids = [UUID().uuidString, UUID().uuidString].sorted()
    try saveJobs(ids: ids, url: url, payload: payload, root: root)
    let downloads = try BackgroundModelFileDownloads(
      identifier: UUID().uuidString, directory: root, configuration: .ephemeral,
      minimumRangeBytes: 16384, maximumConcurrentRequests: 2)
    await downloads.resume()
    var arrivals = requests.makeAsyncIterator()
    for _ in 0..<2 { #expect(await arrivals.next() != nil) }
    try await Task.sleep(for: .milliseconds(50))
    #expect(server.getRequestCount == 2)
    try await downloads.remove(id: ids[0])
    for _ in 0..<2 { #expect(await arrivals.next() != nil) }
    #expect(server.getRequestCount == 4)
    try await downloads.remove(id: ids[1])
  }

  private func saveJob(
    id: String, url: URL, payload: Data, root: URL, parts: [[String: Int]]? = nil
  ) throws {
    try saveJobs(ids: [id], url: url, payload: payload, root: root, parts: parts)
  }
  private func saveJobs(
    ids: [String], url: URL, payload: Data, root: URL, parts: [[String: Int]]? = nil
  ) throws {
    let digest = SHA256.hash(data: payload).map { String(format: "%02x", $0) }.joined()
    let jobs = Dictionary(
      uniqueKeysWithValues: ids.map { id -> (String, [String: Any]) in
        var job: [String: Any] = [
          "id": id, "url": url.absoluteString, "bytes": payload.count, "sha256": digest,
          "ready": false,
        ]
        if let parts {
          job["parts"] = parts
          job["rangeChecked"] = true
        }
        return (id, job)
      })
    try JSONSerialization.data(withJSONObject: jobs).write(
      to: root.appendingPathComponent("downloads.json"))
  }

  @Test(arguments: [200, 206])
  func completeHTTPResponsesPassFullFileVerification(status: Int) async throws {
    let payload = Data("complete model payload".utf8)
    let result = try await transfer(body: payload, expected: payload, status: status)
    #expect(result.state == .ready)
    #expect(result.payload == payload)
  }

  @Test func partialHTTP206CannotInstallAnIncompleteFile() async throws {
    let payload = Data("complete model payload".utf8)
    let body = Data(payload.prefix(5))
    let result = try await transfer(body: body, expected: payload, status: 206)
    guard case .failed(let message) = result.state else {
      Issue.record("Incomplete HTTP 206 was accepted")
      return
    }
    #expect(message.lowercased().contains("checksum mismatch"))
    #expect(
      message.contains(SHA256.hash(data: payload).map { String(format: "%02x", $0) }.joined()))
    #expect(message.contains(SHA256.hash(data: body).map { String(format: "%02x", $0) }.joined()))
    #expect(result.payload == nil)
  }

  @Test func completeHTTP206StillRequiresTheExpectedSHA256() async throws {
    let result = try await transfer(
      body: Data("wrong model".utf8), expected: Data("right model".utf8), status: 206)
    guard case .failed(let message) = result.state else {
      Issue.record("HTTP 206 bypassed checksum verification")
      return
    }
    #expect(message.lowercased().contains("checksum"))
    #expect(result.payload == nil)
  }

  @Test(arguments: [403, 503])
  func failedHTTPResponsesRetainStatusAndTransferredBytes(status: Int) async throws {
    let body = Data("server error".utf8)
    let result = try await transfer(body: body, expected: body, status: status)
    guard case .failed(let message) = result.state else {
      Issue.record("HTTP error was accepted")
      return
    }
    #expect(message.contains("HTTP \(status)"))
    #expect(message.contains("127.0.0.1"))
    #expect(!message.contains("did not return the model file"))
    #expect(result.persistedError == message)
    #expect(result.payload == nil)
  }

  private func transfer(body: Data, expected: Data, status: Int) async throws -> (
    state: BackgroundModelFileState?, payload: Data?, persistedError: String?
  ) {
    let server = LocalRangeHTTPServer(payload: body)
    server.fullBodyStatus = status
    let url = try server.start()
    defer { server.stop() }
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: root) }
    let id = UUID().uuidString
    let digest = SHA256.hash(data: expected).map { String(format: "%02x", $0) }.joined()
    let job: [String: Any] = [
      "id": id, "url": url.absoluteString, "bytes": expected.count, "sha256": digest,
      "ready": false,
    ]
    try JSONSerialization.data(withJSONObject: [id: job]).write(
      to: root.appendingPathComponent("downloads.json"))
    let downloads = try BackgroundModelFileDownloads(
      identifier: UUID().uuidString, directory: root, configuration: .ephemeral)
    var state: BackgroundModelFileState?
    downloads.onChange = { _, value in state = value }
    await downloads.resume()
    for _ in 0..<300 {
      if state == .ready { break }
      if case .failed = state { break }
      try await Task.sleep(for: .milliseconds(10))
    }
    let saved =
      try JSONSerialization.jsonObject(
        with: Data(contentsOf: root.appendingPathComponent("downloads.json")))
      as? [String: [String: Any]]
    return (
      state, try? Data(contentsOf: downloads.fileURL(for: id)), saved?[id]?["error"] as? String
    )
  }

  @Test func persistedTransferReattachesVerifiesAndRechecksReusedPayload() async throws {
    let payload = Data("verified model payload".utf8)
    let server = LocalRangeHTTPServer(payload: payload)
    let url = try server.start()
    defer { server.stop() }
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: root) }
    let id = UUID().uuidString
    let digest = SHA256.hash(data: payload).map { String(format: "%02x", $0) }.joined()
    let job: [String: Any] = [
      "id": id, "url": url.absoluteString, "bytes": payload.count, "sha256": digest, "ready": false,
    ]
    try JSONSerialization.data(withJSONObject: [id: job]).write(
      to: root.appendingPathComponent("downloads.json"))
    let downloads = try BackgroundModelFileDownloads(
      identifier: UUID().uuidString, directory: root, configuration: .ephemeral)
    var state: BackgroundModelFileState?
    downloads.onChange = { _, value in state = value }
    await downloads.resume()
    for _ in 0..<300 {
      if state == .ready { break }
      try await Task.sleep(for: .milliseconds(10))
    }
    #expect(state == .ready)
    #expect(try Data(contentsOf: downloads.fileURL(for: id)) == payload)
    try Data("corrupted payload".utf8).write(to: downloads.fileURL(for: id))
    let reopened = try BackgroundModelFileDownloads(
      identifier: UUID().uuidString, directory: root, configuration: .ephemeral)
    reopened.onChange = { _, value in state = value }
    await reopened.resume()
    for _ in 0..<300 {
      if case .failed = state { break }
      try await Task.sleep(for: .milliseconds(10))
    }
    guard case .failed = state else {
      Issue.record("A reused corrupt payload was accepted")
      return
    }
    try await reopened.remove(id: id)
    #expect(!FileManager.default.fileExists(atPath: downloads.fileURL(for: id).path))
  }

  @Test(arguments: [false, true])
  func relaunchRecoversPayloadFromEitherCrashWindow(readyFlag: Bool) async throws {
    let payload = Data("crash window payload".utf8)
    let server = LocalRangeHTTPServer(payload: payload)
    let url = try server.start()
    defer { server.stop() }
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: root) }
    let id = UUID().uuidString
    let digest = SHA256.hash(data: payload).map { String(format: "%02x", $0) }.joined()
    let job: [String: Any] = [
      "id": id, "url": url.absoluteString, "bytes": payload.count, "sha256": digest,
      "ready": readyFlag,
    ]
    try JSONSerialization.data(withJSONObject: [id: job]).write(
      to: root.appendingPathComponent("downloads.json"))
    // ready=true models the pre-fix crash (payload already staged, flag
    // never cleared); ready=false the journal-first crash (payload intact).
    let stagedName = readyFlag ? id + ".incoming" : id + ".payload"
    try payload.write(to: root.appendingPathComponent(stagedName))
    let downloads = try BackgroundModelFileDownloads(
      identifier: UUID().uuidString, directory: root, configuration: .ephemeral)
    var state: BackgroundModelFileState?
    downloads.onChange = { _, value in state = value }
    await downloads.resume()
    for _ in 0..<300 {
      if state == .ready { break }
      if case .failed = state { break }
      try await Task.sleep(for: .milliseconds(10))
    }
    #expect(state == .ready)
    #expect(try Data(contentsOf: downloads.fileURL(for: id)) == payload)
    #expect(server.getRequestCount == 0)
  }

  @Test func cancelPersistsAndRelaunchReportsCancelledWithoutTransferring() async throws {
    let payload = Data("cancel me".utf8)
    let server = LocalRangeHTTPServer(payload: payload)
    let url = try server.start()
    defer { server.stop() }
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: root) }
    let id = UUID().uuidString
    try saveJob(id: id, url: url, payload: payload, root: root)
    let downloads = try BackgroundModelFileDownloads(
      identifier: UUID().uuidString, directory: root, configuration: .ephemeral)
    var state: BackgroundModelFileState?
    downloads.onChange = { _, value in state = value }
    try await downloads.cancel(id: id)
    #expect(state == .cancelled)
    await downloads.resume()
    #expect(state == .cancelled)
    #expect(server.getRequestCount == 0)
    let saved =
      try JSONSerialization.jsonObject(
        with: Data(contentsOf: root.appendingPathComponent("downloads.json")))
      as? [String: [String: Any]]
    #expect(saved?[id]?["cancelled"] as? Bool == true)
  }

  @Test func cancelThenStartRetainsCompletedPartsAndResumes() async throws {
    let payload = Data((0..<32768).map { UInt8($0 % 251) })
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: root) }
    let id = UUID().uuidString
    let url = URL(string: "https://huggingface.co/test/repo/resolve/main/model.gguf")!
    let digest = SHA256.hash(data: payload).map { String(format: "%02x", $0) }.joined()
    let parts = (0..<4).map { ["offset": $0 * 8192, "length": 8192] }
    try saveJob(id: id, url: url, payload: payload, root: root, parts: parts)
    for index in 0..<4 {
      try payload.subdata(in: index * 8192..<(index + 1) * 8192)
        .write(to: root.appendingPathComponent("\(id).\(index).part"))
    }
    let downloads = try BackgroundModelFileDownloads(
      identifier: UUID().uuidString, directory: root, configuration: .ephemeral,
      metadataResolver: { _ in
        try ModelFileMetadata(sizeBytes: Int64(payload.count), checksum: .sha256(digest))
      })
    var state: BackgroundModelFileState?
    downloads.onChange = { _, value in state = value }
    try await downloads.cancel(id: id)
    #expect(state == .cancelled)
    for index in 0..<4 {
      #expect(FileManager.default.fileExists(atPath: root.appendingPathComponent("\(id).\(index).part").path))
    }
    try await downloads.start(id: id, from: url)
    for _ in 0..<300 {
      if state == .ready { break }
      if case .failed = state { break }
      try await Task.sleep(for: .milliseconds(10))
    }
    #expect(state == .ready)
    #expect(try Data(contentsOf: downloads.fileURL(for: id)) == payload)
    let saved =
      try JSONSerialization.jsonObject(
        with: Data(contentsOf: root.appendingPathComponent("downloads.json")))
      as? [String: [String: Any]]
    #expect(saved?[id]?["cancelled"] == nil)
    // Cancelling a completed job is rejected rather than silently undone.
    await #expect(throws: ModelAssetError.self) {
      try await downloads.cancel(id: id)
    }
  }

  @Test(.timeLimit(.minutes(1)))
  func concurrentAndLateWaitersAllReturnWhenEventsFinish() async throws {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: root) }
    let downloads = try BackgroundModelFileDownloads(
      identifier: UUID().uuidString, directory: root, configuration: .ephemeral)
    let first = Task { await downloads.waitForBackgroundEvents() }
    let second = Task { await downloads.waitForBackgroundEvents() }
    try await Task.sleep(for: .milliseconds(100))
    downloads.simulateBackgroundEventsFinishedForTesting()
    try await first.value
    try await second.value
    // A caller arriving after the finish also returns immediately: the
    // finished flag is level-based, not consumed by the first caller.
    await downloads.waitForBackgroundEvents()
  }
}
