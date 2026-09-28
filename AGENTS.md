# SwiftModelHub

- Pure Swift model downloads and shared storage; no inference engines or app catalogs.
- Preserve existing cache paths and App Group ownership semantics.
- Verify HF downloads against Hub metadata, including reused files. Never log credentials.
- Keep tests model-free, using temporary directories and local HTTP fixtures.
- Run `swift test --no-parallel`; build/test consumers sequentially after API changes.
- Never commit weights, cache contents, recordings, logs, or build products.
