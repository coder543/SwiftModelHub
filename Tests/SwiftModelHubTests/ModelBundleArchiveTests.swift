import Dispatch
import Foundation
import Synchronization
import Testing

@testable import SwiftModelHub

struct ModelBundleArchiveTests {
  @Test func cancellingInstallationBeforePublicationPreservesExistingBundle() async throws {
    let base = URL.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: base, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: base) }
    let archive = base.appendingPathComponent("bundle.tar")
    let destination = base.appendingPathComponent("model")
    try FileManager.default.createDirectory(at: destination, withIntermediateDirectories: true)
    try Data("original".utf8).write(to: destination.appendingPathComponent("weights"))
    try fixture(path: "weights", contents: Data("replacement".utf8)).write(to: archive)
    let entered = Mutex(false)
    let release = DispatchSemaphore(value: 0)
    let installation = Task {
      try await ModelBundleArchive.install(at: archive, into: destination) { _ in
        entered.withLock { $0 = true }
        release.wait()
      }
    }
    let deadline = ContinuousClock.now + .seconds(5)
    while !entered.withLock({ $0 }), ContinuousClock.now < deadline {
      try await Task.sleep(for: .milliseconds(1))
    }
    let reachedValidation = entered.withLock { $0 }
    installation.cancel()
    release.signal()
    #expect(reachedValidation)
    await #expect(throws: CancellationError.self) { try await installation.value }
    #expect(
      try Data(contentsOf: destination.appendingPathComponent("weights")) == Data("original".utf8))
    #expect(
      try FileManager.default.contentsOfDirectory(atPath: base.path).sorted() == [
        "bundle.tar", "model",
      ])
  }
  @Test func validArchiveInstallsAndFailedReplacementPreservesOldBundle() async throws {
    let base = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: base, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: base) }
    let archive = base.appendingPathComponent("bundle.tar")
    let destination = base.appendingPathComponent("model")
    try fixture(path: "weights", contents: Data("original".utf8)).write(to: archive)
    try await ModelBundleArchive.install(at: archive, into: destination) { directory in
      let bytes = try Data(contentsOf: directory.appendingPathComponent("weights"))
      #expect(bytes == Data("original".utf8))
    }
    try fixture(path: "weights", contents: Data("replacement".utf8)).write(to: archive)
    await #expect(throws: ModelBundleArchive.ArchiveError.self) {
      try await ModelBundleArchive.install(at: archive, into: destination) { _ in
        throw ModelBundleArchive.ArchiveError.invalid("fixture validation failed")
      }
    }
    #expect(
      try Data(contentsOf: destination.appendingPathComponent("weights")) == Data("original".utf8))
  }

  @Test func traversalLinksTruncationAndExcessiveSizesAreRejected() throws {
    let base = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: base, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: base) }
    let archive = base.appendingPathComponent("bundle.tar")
    for bytes in [
      fixture(path: "../escape", contents: Data()),
      fixture(path: "link", contents: Data(), type: 50),
      Data(fixture(path: "weights", contents: Data("abc".utf8)).prefix(514)),
    ] {
      try bytes.write(to: archive)
      #expect(throws: ModelBundleArchive.ArchiveError.self) {
        try ModelBundleArchive.extract(
          archive, to: base.appendingPathComponent("extract"), maximumBytes: 100)
      }
    }
    try fixture(path: "weights", contents: Data(repeating: 1, count: 200)).write(to: archive)
    #expect(throws: ModelBundleArchive.ArchiveError.self) {
      try ModelBundleArchive.extract(
        archive, to: base.appendingPathComponent("extract"), maximumBytes: 100)
    }
    #expect(
      !FileManager.default.fileExists(
        atPath: base.deletingLastPathComponent().appendingPathComponent("escape").path))
  }

  private func fixture(path: String, contents: Data, type: UInt8 = 48) -> Data {
    var header = [UInt8](repeating: 0, count: 512)
    func put(_ string: String, at offset: Int) {
      for (i, byte) in string.utf8.enumerated() { header[offset + i] = byte }
    }
    put(path, at: 0)
    put(String(format: "%011o", contents.count), at: 124)
    header[156] = type
    put("ustar", at: 257)
    for i in 148..<156 { header[i] = 32 }
    put(String(format: "%06o", header.reduce(0) { $0 + Int($1) }) + "\0 ", at: 148)
    return Data(header) + contents + Data(repeating: 0, count: (512 - contents.count % 512) % 512)
      + Data(repeating: 0, count: 1024)
  }
}
