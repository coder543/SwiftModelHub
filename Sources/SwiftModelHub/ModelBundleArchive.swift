import Foundation

/// Installs an uncompressed POSIX ustar payload with bounded memory. Download
/// verification belongs to the downloader; archive extraction validates paths,
/// header checksums, file types and lengths before atomically replacing a bundle.
public enum ModelBundleArchive {
  public enum ArchiveError: Error, LocalizedError {
    case invalid(String)
    public var errorDescription: String? {
      switch self {
      case .invalid(let reason): "Invalid model archive: \(reason)"
      }
    }
  }

  public static func install(
    at archive: URL, into destination: URL,
    maximumBytes: Int64 = 4_000_000_000,
    validate: @escaping @Sendable (URL) throws -> Void
  ) async throws {
    let extraction = Task.detached {
      let fm = FileManager.default
      let parent = destination.deletingLastPathComponent()
      try fm.createDirectory(at: parent, withIntermediateDirectories: true)
      let staging = parent.appendingPathComponent(".extract-" + UUID().uuidString)
      try fm.createDirectory(at: staging, withIntermediateDirectories: true)
      defer { try? fm.removeItem(at: staging) }
      try extract(archive, to: staging, maximumBytes: maximumBytes)
      try validate(staging)
      try Task.checkCancellation()
      // Keep the previous bundle until a complete validated replacement
      // exists, and restore it if the final rename fails.
      let backup = parent.appendingPathComponent(".previous-" + UUID().uuidString)
      let exists = fm.fileExists(atPath: destination.path)
      if exists { try fm.moveItem(at: destination, to: backup) }
      do { try fm.moveItem(at: staging, to: destination) } catch {
        if exists { try? fm.moveItem(at: backup, to: destination) }
        throw error
      }
      if exists { try? fm.removeItem(at: backup) }
    }
    try await withTaskCancellationHandler {
      try await extraction.value
    } onCancel: {
      extraction.cancel()
    }
  }

  static func extract(_ archive: URL, to directory: URL, maximumBytes: Int64) throws {
    let input = try FileHandle(forReadingFrom: archive)
    defer { try? input.close() }
    var paths = Set<String>()
    var total: Int64 = 0
    var entries = 0
    while true {
      try Task.checkCancellation()
      guard let header = try input.read(upToCount: 512), header.count == 512 else {
        throw ArchiveError.invalid("truncated header")
      }
      if header.allSatisfy({ $0 == 0 }) {
        guard let second = try input.read(upToCount: 512), second.count == 512,
          second.allSatisfy({ $0 == 0 })
        else {
          throw ArchiveError.invalid("missing end marker")
        }
        guard entries > 0 else { throw ArchiveError.invalid("empty bundle") }
        return
      }
      func string(_ range: Range<Int>) throws -> String {
        let bytes = header[range].prefix(while: { $0 != 0 })
        guard let text = String(data: Data(bytes), encoding: .utf8) else {
          throw ArchiveError.invalid("invalid name")
        }
        return text
      }
      func octal(_ range: Range<Int>) throws -> Int64 {
        let text = try string(range).trimmingCharacters(in: .whitespaces)
        guard !text.isEmpty, text.allSatisfy({ "01234567".contains($0) }),
          let value = Int64(text, radix: 8)
        else {
          throw ArchiveError.invalid("invalid numeric field")
        }
        return value
      }
      let checksum = try octal(148..<156)
      let actual = header.enumerated().reduce(Int64(0)) {
        $0 + ((148..<156).contains($1.offset) ? 32 : Int64($1.element))
      }
      guard checksum == actual, try string(257..<263) == "ustar" else {
        throw ArchiveError.invalid("invalid ustar header")
      }
      let prefix = try string(345..<500)
      let name = try string(0..<100)
      let combined = prefix.isEmpty ? name : prefix + "/" + name
      let path = combined.hasSuffix("/") ? String(combined.dropLast()) : combined
      guard !path.isEmpty, !path.contains("\\"), !path.contains(":"),
        path.split(separator: "/", omittingEmptySubsequences: false).allSatisfy({
          !$0.isEmpty && $0 != "." && $0 != ".."
        }),
        paths.insert(path).inserted
      else { throw ArchiveError.invalid("unsafe or duplicate path") }
      let length = try octal(124..<136)
      let type = header[156]
      entries += 1
      guard entries <= 100_000, length <= maximumBytes - total else {
        throw ArchiveError.invalid("bundle too large")
      }
      let target = directory.appendingPathComponent(path)
      if type == 53 {  // directory
        guard length == 0 else { throw ArchiveError.invalid("directory contains data") }
        try FileManager.default.createDirectory(at: target, withIntermediateDirectories: true)
      } else if type == 48 || type == 0 {
        total += length
        try FileManager.default.createDirectory(
          at: target.deletingLastPathComponent(), withIntermediateDirectories: true)
        guard FileManager.default.createFile(atPath: target.path, contents: nil) else {
          throw ArchiveError.invalid("cannot create file")
        }
        let output = try FileHandle(forWritingTo: target)
        do {
          var remaining = length
          while remaining > 0 {
            try Task.checkCancellation()
            let count = Int(min(262_144, remaining))
            try autoreleasepool {
              guard let bytes = try input.read(upToCount: count), bytes.count == count else {
                throw ArchiveError.invalid("truncated file")
              }
              try output.write(contentsOf: bytes)
            }
            remaining -= Int64(count)
          }
          try output.close()
        } catch {
          try? output.close()
          throw error
        }
        let padding = Int((512 - length % 512) % 512)
        if padding > 0 {
          guard try input.read(upToCount: padding)?.count == padding else {
            throw ArchiveError.invalid("truncated padding")
          }
        }
      } else {
        throw ArchiveError.invalid("unsupported file type")
      }
    }
  }
}
