# SwiftModelHub

Hugging Face downloads and shared model storage for Swift apps — no inference
engine, llama.cpp, native binaries, or model weights included. You bring the
catalog and the layout decisions; SwiftModelHub handles the transfers,
checksum verification from Hub metadata, progress, and App Group storage.
It's the download layer behind several Swift apps.

Add the `SwiftModelHub` library product to your app and `import SwiftModelHub`.
This package does not own inference KV caches, Core AI specialization caches,
or model-specific bundle validation — those stay with your app.

## Quickstart

Describe a model with a `ModelAsset`, hand your catalog and an
application-support directory to the manager, and download:

```swift
import SwiftModelHub

let appDirectory = FileManager.default.urls(
    for: .applicationSupportDirectory, in: .userDomainMask)[0]
let downloadURL = URL(
    string: "https://huggingface.co/example/my-model/resolve/main/model.gguf")!

let model = ModelAsset(
    id: "my-model",
    displayName: "My Model",
    quantization: "Q4_K_M",
    fileName: "model.gguf",
    downloadURL: downloadURL)
let manager = HuggingFaceModelAssetManager(
    catalog: [model],
    applicationSupportDirectory: appDirectory)

try await manager.downloadLanguageModel(model) { progress in
    print(progress.fraction) // or update your download UI
}

// Synchronous and nonisolated — no `await` needed:
let modelURL = manager.localModelURL(for: model)
```

A few things worth knowing right away:

- `HuggingFaceModelAssetManager` is an actor. The progress closure is
  `@MainActor`, so you can update UI state directly from it.
- `localModelURL(for:)` only derives where the file lives; it doesn't promise
  the file exists. Ask `status(for:)` when you need to know that (more below).
- `downloadLanguageModel(_:verification:progress:)` downloads the model and
  the companions your catalog entry declares, and verifies bytes against
  Hugging Face digests before publishing them and before reusing files that
  are already present.

## Core concepts

### Managed models

Your `ModelAsset` catalog is the source of truth. Beyond the main file you
can declare `additionalShards`, a speculative drafter
(`LanguageModelDrafterAsset`), and a multimodal projector
(`LanguageModelProjectorAsset`). Set `projectorIsRequired` when a missing
projector must block the model; a drafter is only fetched by default when
its catalog entry has `isEnabledByDefault` set, so enabling one is an
explicit catalog choice.

Lifecycle helpers cover the rest of the managed flow: `status(for:)` and
`statuses()` report presence, `discoveredLocalModels(excluding:)` finds
GGUF files placed in the models directory, `cancelLanguageModelDownload(_:)`
cancels an in-flight download, and
`deleteLanguageModel(_:preservingModelsFor:)` removes a model's files while
keeping companions still shared with the models you list.

Transfers are shared across the manager instance: ten request slots serve
every file it downloads. Files of at least 128 MiB use two to ten HTTP
ranges (roughly 64 MiB per range, up to the ten-range cap) while leaving
unused slots for other files; servers without range support get a single
stream. A failed range download never installs an incomplete file.

### One-off files

For non-GGUF files and bundles you lay out yourself — Core ML bundles,
configuration files, anything that isn't a catalog `ModelAsset` — use
`downloadFile(from:to:verification:progress:)`:

```swift
try await manager.downloadFile(from: fileURL, to: destination) { progress in
    print(progress.fraction)
}
```

You own the repository listing, revision selection, destination layout, and
bundle validation. The downloader creates parent directories, reuses an
existing destination only when its bytes verify, and preserves the existing
destination when a transfer or checksum check fails. Use the same manager
instance as your managed downloads and the file shares the same ten-slot
transfer pool; call it concurrently for each file in a bundle.

### Snapshots: pin one revision per transfer

When a repository ships several distributions, resolve one snapshot first
so every file in a transfer comes from the same commit:

```swift
let snapshot = try await HuggingFaceSnapshot.resolve(
    repository: "owner/model", prefix: "watch/")
for file in snapshot.files {
    // file.downloadURL is pinned to snapshot.revision
}
```

`resolve(repository:revision:prefix:)` defaults `revision` to `main`; the
returned `revision` is the concrete commit SHA the Hub resolved, and every
file URL uses it. Files carry Hub-reported paths (relative to `prefix`),
sizes, and LFS SHA-256 digests where available — useful for selection and
planning. The downloaders still obtain their verification digest from Hub
metadata themselves; you never pass a size or checksum in.

### Example: downloading a model bundle

Many models ship as a directory of files — encoder/decoder graphs,
tokenizers, configs — published as one repository revision. There is no
catalog type for these: you resolve a snapshot, download the files you
selected into a staging directory named for the pinned revision (so a
retry reuses what's already verified), validate the staged bundle with
your own checks, and only then publish it over the installed copy:

```swift
func downloadBundle(
    manager: HuggingFaceModelAssetManager, root: URL, destination: URL
) async throws {
    let snapshot = try await HuggingFaceSnapshot.resolve(
        repository: "owner/speech-model", prefix: "model/")
    // Selection is yours: which files this bundle needs. Paths here are
    // relative to the prefix, matching `snapshot.files`.
    let required: Set<String> = [
        "encoder.mlmodelc/data.bin", "decoder.mlmodelc/data.bin", "tokens.txt",
    ]
    let files = snapshot.files.filter { required.contains($0.path) }

    let fm = FileManager.default
    let stage = root.appending(path: ".\(snapshot.revision).download")
    try fm.createDirectory(at: stage, withIntermediateDirectories: true)
    defer { try? fm.removeItem(at: stage) }

    // Reuse the installed copy's files: `downloadFile` verifies any
    // existing destination against Hub metadata before reusing it, and
    // fetches whatever is missing or mismatched.
    for file in files {
        let previous = destination.appending(path: file.path)
        if fm.fileExists(atPath: previous.path) {
            let staged = stage.appending(path: file.path)
            try fm.createDirectory(
                at: staged.deletingLastPathComponent(), withIntermediateDirectories: true)
            try fm.copyItem(at: previous, to: staged)
        }
    }

    try await withThrowingTaskGroup(of: Void.self) { group in
        for file in files {
            group.addTask {
                try await manager.downloadFile(
                    from: file.downloadURL, to: stage.appending(path: file.path)
                ) { _ in /* aggregate progress here if you need it */ }
            }
        }
    }

    try validateBundle(at: stage) // your bundle semantics, not the hub's

    if fm.fileExists(atPath: destination.path) {
        _ = try fm.replaceItemAt(destination, withItemAt: stage)
    } else {
        try fm.moveItem(at: stage, to: destination)
    }
}
```

Every file's bytes are verified against its Hub digest before
publication; a failed or cancelled transfer leaves the installed bundle
untouched. On watchOS, the same flow uses `BackgroundModelFileDownloads`
per file (next section) with your validation and publish step after
`.ready`. If your bundles ship as uncompressed tar archives instead,
`ModelBundleArchive.install(at:into:maximumBytes:validate:)` below does
the staging and publication for you.

### Background downloads (iOS and watchOS)

`BackgroundModelFileDownloads` provides durable single-file transfers that
survive relaunch. You supply a stable URLSession identifier and a transfer
directory (plus an optional `sharedContainerIdentifier:`), and the type is
`@MainActor`:

```swift
let downloads = try BackgroundModelFileDownloads(
    identifier: "com.example.model-downloads", directory: transferDirectory)
downloads.onChange = { id, state in print(id, state) } // set before start/resume
try await downloads.start(id: jobID, from: url)
await downloads.resume()
```

Job ids must be UUID strings (they name the job's files), and start URLs
must be HTTPS Hugging Face `/resolve/` URLs, whose Hub metadata supplies
the digest every completed file is checked against before it becomes
`.ready`. Set `onChange` before `start`/`resume` or state callbacks are
missed. `resume()` reconnects to transfers after a relaunch; `cancel(id:)`
stops a job's transfers but keeps its record and downloaded parts so a
later `start(id:from:)` with the same URL resumes cheaply, while
`remove(id:)` deletes the job and its files. Wire the platform's
background URLSession event handler to `waitForBackgroundEvents()` — any
number of concurrent callers may await it. Large files use the same
128 MiB threshold and two-to-ten-range plan as foreground downloads, and
completed ranges survive relaunch.

### Archives

`ModelBundleArchive.install(at:into:maximumBytes:validate:)` is the
one-liner for uncompressed USTAR bundles: it extracts with bounded buffers,
rejects unsafe paths, links, malformed headers, and oversized archives,
runs your `validate` closure on the staged bundle, then replaces only the
selected destination — a failed validation or cancellation before
publication preserves the installed bundle. What the bundle means remains
your call.

### Sharing between your apps

Pass `sharedStorage:` when two or more of your apps, entitled to the same
App Group, should share downloaded bytes:

```swift
let shared = SharedModelStorage(
    appGroupIdentifier: "group.com.example.Models",
    clientIdentifier: "com.example.shared-models")
let manager = HuggingFaceModelAssetManager(
    catalog: catalog,
    applicationSupportDirectory: appDirectory,
    sharedStorage: shared)
```

`clientIdentifier` is *your* configured namespace — the hub reserves none.
Apps that configure the same identifier share one directory in the App
Group container; distinct identifiers keep clients isolated (a bundle
identifier is a natural private choice). Each client retains a hard link
to a single content-addressed blob, so identical contents occupy one copy,
different revisions stay distinct, and removing a model in one app
preserves the other app's file. Concurrent requests for the same source
URL share one download. Use the same resolved snapshot URLs in both
catalogs to reuse downloads without fetching them again.

Your original application-support directory remains the migration source:
status, discovery, and download calls adopt legacy private files into
shared storage after verifying them against the source index or Hugging
Face metadata (SHA-256 for LFS files, Git blob SHA-1 otherwise). Unverified
legacy files stay in place, and a requested revision is downloaded when
its provenance can't be established; local files can migrate without
remote metadata. Omit `sharedStorage` and everything stays in your private
application-support directory. Direct `downloadFile` destinations remain
caller-managed, and this sharing covers downloaded assets only — not
selections, conversations, loaded models, or KV caches. If the App Group
is unavailable, existing private files remain readable but new shared
downloads report a configuration error instead of silently creating
duplicate private downloads.

### Checking for updates

`HuggingFaceModelUpdates.check` compares an installed bundle (or selected
paths within a repository prefix) against the checksums of one current
`main` snapshot. It ignores documentation and license files, caches local
content digests privately, and reports the changed runtime paths; checking
never downloads weights or changes installed files. Pass
`honoringLocalEvaluationReceipt: false` if you don't want a local
`.hf-local-evaluation.json` receipt to suppress replacing an unpublished
evaluation bundle with its older published baseline.

## Status & verification

This is the one distinction worth internalising early — once it clicks,
the rest of the API feels natural, so please don't let the length of this
section put you off.

`status(for:)` reports *presence*, cheaply and without hashing anything:
`.missing` when the main file isn't there, `.incomplete(URL)` when the
main file is present but a required shard, drafter, or projector isn't,
and `.complete(URL)` when every required file exists — with `isComplete`
as the convenient boolean spelling.

Presence is not integrity. A truncated file, or a file from the wrong
revision, still reports `.complete`; "complete" simply means "the files
are on disk." Integrity comes from the download paths —
`downloadLanguageModel` and `downloadFile` verify against Hub digests
before publication and before reuse — or from an explicit
`verify(_:verification:)` call, which hashes the present components
against Hub metadata and returns the presence status (missing files just
report `.missing`/`.incomplete`). If your app loads files it did not
download through the hub in this process, verify before trusting them;
local file URLs are reported by presence only.

Under the hood, Hugging Face downloads verify the Hub's SHA-256 for
LFS/Xet files, or Git blob SHA-1 for ordinary Git files. The checksum is
captured from Hub metadata before any CDN redirection, and a missing or
invalid Hub checksum fails the download. Hashing runs in bounded buffers
off your executor with cancellation checks, and a mismatch preserves the
existing destination while discarding only the failed staging transfer.
Download and storage APIs never accept caller-provided sizes or checksums:
verification digests always come from Hugging Face Hub metadata, and any
sizes in your own catalog types are for display only.

Two policies control what happens when no digest is available.
`downloadLanguageModel`, `downloadFile`, and `verify` all default to
`.hubMetadataRequired`, which fails closed — a URL without a Hub digest
cannot be downloaded or reused. Pass `.allowUnverified` explicitly, at the
call site, only for trusted non-Hub origins such as mirrors, local
servers, or custom URLs, so the trust decision stays visible in your code.
Hub-host URLs (`huggingface.co`, `hf.co`, and their subdomains) always
fail closed when no digest can be obtained, whatever the policy. One
current limitation, stated plainly: public repositories only — no
Hugging Face token is read or sent.

## Errors & cancellation

Downloads throw the typed `ModelAssetError` (for example
`httpStatus(code:host:)`, `verificationRequired`, `alreadyDownloading`,
`missingProjector`), checksum problems throw
`ModelDownloadIntegrityError`, and cancellation — whether from cancelling
the calling task or calling `cancelLanguageModelDownload(_:)` — always
throws `CancellationError`, covering HEAD probes, transfers, and hashing.
HTTP failures carry only the status code and host, never resolved URLs,
so signed CDN query strings and credentials can't leak into errors you log
or display.

## Requirements

Swift 6.2; macOS 26.4+, iOS 16.4+, or watchOS 27.0+.

## Verification

Run `swift test --no-parallel`. Tests are model-free: they use local HTTP
fixtures and temporary directories, and cover range downloads, fallback,
cancellation, corruption, reuse, shared references, and publication
recovery without downloading model weights.

## License

Licensed under the Apache License, Version 2.0 (see `LICENSE`).
