# Benchmark Design

The benchmark uses small coding/debugging, data/tool-use, and multi-step engineering tasks. Each task has a versioned JSON specification and a fixture workspace. Fixtures intentionally contain defects so an agent can encounter an observable abnormal event and attempt recovery.

The benchmark is not intended to substitute for large public software-engineering benchmarks. Its purpose is experimental control: known success criteria, task-level grouping, repeatable environments, and an evaluator whose evidence can be inspected independently.

Real runs use the Groq provider. Mock runs are for tests only.

## Product role
The same task definitions power the built-in demonstration runtime. Product demonstrations use DEMO provenance and do not enter the real research dataset.
