# SwiftModelHub

- Pure Swift model downloads and shared storage; no inference engines or app catalogs.
- Preserve existing cache paths and App Group ownership semantics.
- Verify HF downloads against Hub metadata, including reused files. Never log credentials.
- Download and storage APIs must not accept caller-provided sizes or checksums. Obtain SHA-256 or Git blob SHA-1 from HF; reject missing or invalid checksums. Sizes are for progress and range planning only, never full-file verification.
- Keep tests model-free, using temporary directories and local HTTP fixtures.
- Run `swift test --no-parallel`; build/test consumers sequentially after API changes.
- Never commit weights, cache contents, recordings, logs, or build products.
