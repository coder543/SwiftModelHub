# SwiftModelHub

Hugging Face downloads and shared model storage for Swift apps.
No inference engine, llama.cpp, native binary targets, or model weights.

Requires Swift 6.2, macOS 26.4+ or iOS 16.4+. Add the `SwiftModelHub` library
product to your app and import `SwiftModelHub`. For local development, clone
this repository beside Lexeme, VoiceTyper, Compendium and SwiftLlamaCPP.

This package owns file transfers, checksum verification, asset descriptions,
progress reporting, and App Group disk storage. It does not own inference KV
caches or Core AI specialization caches. The app owns its catalog, snapshot
selection and model-specific bundle validation. Existing client storage roots
and shared directory conventions are preserved from SwiftLlamaCPP.

## Download and manage models

```swift
import SwiftModelHub

let model = ModelAsset(
    id: "my-model", displayName: "My Model", quantization: "Q4_K_M",
    fileName: "model.gguf", downloadURL: downloadURL)
let assets = HuggingFaceModelAssetManager(catalog: [model], applicationSupportDirectory: appDirectory)
try await assets.downloadLanguageModel(model) { progress in
    // Main-actor callback: update the app's download UI.
    print(progress.summary)
}
let modelURL = await assets.localModelURL(for: model)
```

The app supplies its own catalog and application-support root. Models live beneath its
`Models` directory. Hugging Face repository paths are preserved; callers can also supply
custom URLs and local files. Optional projector and drafter assets are explicit.
The downloader shares ten transfer slots across all files on an asset manager. Files of
at least 128 MiB use two to ten ranges (roughly 64 MiB per range until the ten-range cap),
leaving unused slots for other files. Servers without range support use one stream.
Cancellation covers HEAD probes and writes; failures never install
an incomplete range download. No Hugging Face token is read or sent. Discovery does not
delete existing model files. `cancelLanguageModelDownload`, `deleteLanguageModel`, `status`,
and `discoveredLocalModels` cover lifecycle operations.

For Core ML bundles or other non-GGUF assets, call `downloadFile(from:to:expectedFileSizeBytes:progress:)`
concurrently for each file, using the same manager. The caller owns repository file listing,
revision selection, and bundle layout. The downloader creates parent directories, reuses
files matching the supplied size and checksum, and validates downloads before replacing their destinations.
Cancel the calling task to cancel a file's active and queued transfers.

All Hugging Face resolve downloads verify the Hub's SHA-256 for LFS/Xet files,
or Git blob SHA-1 for ordinary Git files. The checksum is captured from Hub
metadata before CDN redirection; missing or invalid Hub checksums fail the
download. Verification covers model, projector, drafter, parallel-range and
single-stream transfers, including reuse of completed files. Hashing uses
bounded buffers and cancellation checks. A mismatch preserves the existing
destination and discards only the failed staging transfer.

Callers do not need publisher checksum manifests for Hugging Face downloads.
For other sources, an explicit `expectedSHA256` can provide verification.
Non-Hub URLs without an explicit checksum retain size validation; the library
cannot invent a trusted digest.

### Background bundle downloads

`HuggingFaceSnapshot.resolve(repository:prefix:)` resolves latest `main` once
and returns immutable download URLs, sizes and available LFS SHA-256 digests.
Use it to select one distribution from a repository that contains several.

`BackgroundModelFileDownloads` supports durable single-file transfers on iOS
and watchOS. The app supplies a stable URLSession identifier, transfer directory
and optional App Group identifier. It retains transfer state across launches,
verifies the supplied digest before reporting `.ready`, and rechecks reused
files after relaunch. Call `resume()` to reconnect to transfers and wire the
platform's background URLSession event handler to `waitForBackgroundEvents()`.
The library does not choose an app group, model catalog or installation path.
Files of at least 128 MiB use concurrent background ranges when the server
advertises range support and the expected size matches. As with foreground
downloads, a file receives two to ten ranges, with ten active requests shared
across files. Smaller files and servers without range support use one request.
Completed ranges survive relaunch; reassembly uses bounded buffers with a
per-block autorelease pool so bridged file buffers do not accumulate. The
complete file must match its SHA-256. Servers that ignore Range fall back to
their full-file response. Resumed HTTP 206 responses retain full verification.
Failed responses report the HTTP status and host without exposing signed CDN URLs;
transport failures include the underlying error domain, code and received byte count.

`ModelBundleArchive.install(at:into:maximumBytes:validate:)` extracts uncompressed
USTAR bundles with bounded buffers. It rejects unsafe paths, links, malformed
headers and oversized archives, validates the staged bundle, then replaces only
the selected destination. Failed validation or cancellation before publication
preserves the installed bundle. Model semantics remain the caller's responsibility.

### Sharing downloaded models between apps

Pass `sharedStorage: SharedModelStorage(appGroupIdentifier:clientIdentifier:)` to the
asset manager. Every participating app needs the same App Group entitlement and its
own stable client identifier (normally its bundle identifier). The invoking apps
choose and register their own App Group; the library contains no fixed identifier.
Omit `sharedStorage` to use only the supplied application-support directory.
For example, two entitled apps can pass their own `group.com.example.Models`
identifier and distinct client identifiers. No particular publisher or app is required.

The original application-support directory remains the migration source. Status and
discovery calls migrate existing downloads after matching their SHA-256 against the
source index or Hugging Face's metadata for the requested URL. Unverified legacy files
stay in place; a requested revision is downloaded if its provenance cannot be established.
Local files can migrate without remote metadata. Each app retains a hard link, so removing
a model in one app preserves the other app's copy. Concurrent requests for the same source
URL share one download through process locks. Identical file contents occupy one shared blob;
different source revisions remain distinct. Use the same resolved snapshot URLs in both catalogs
to reuse downloads without fetching them again.

This shares downloaded model assets, not selections, conversations, loaded models, or
KV caches. Direct `downloadFile` destinations remain caller-managed. Removing an app
does not automatically remove its links while another app still owns the group;
remove unwanted models in that app before uninstalling it. If the group is unavailable,
existing private files remain readable but new shared downloads report a configuration
error instead of silently creating duplicate private downloads.

## Verification

Run `swift test --no-parallel`. Tests use local HTTP fixtures and temporary
files; they cover range downloads, fallback, cancellation, corruption, reuse,
shared references, and publication recovery without downloading model weights.

After publishing a model, compare staging files with the exact HF commit using
`hf cache verify REPOSITORY --revision COMMIT --local-dir STAGING`. Publisher
checksum manifests are unnecessary.

## Repository mirrors

GitHub: `git@github.com:coder543/SwiftModelHub.git` (private).
Forgejo: `forgejo:coder543/SwiftModelHub.git`.

`HuggingFaceModelUpdates` compares an installed bundle (or selected paths within
a repository prefix) to the checksums of one current `main` snapshot. It ignores
documentation and license files, caches local content digests, and reports the
changed runtime paths. Checking never downloads weights or changes installed
files. Explicit model updates can use the existing verified staging downloader.
A locally qualified unpublished bundle may carry `.hf-local-evaluation.json`
with `repository`, `prefix`, and `upstreamRuntimeFiles` (`path: "size:digest"`).
That local receipt suppresses replacing the evaluation with its older published
baseline, until the published runtime inventory changes. It is not intended for
publication and does not bypass download verification.
