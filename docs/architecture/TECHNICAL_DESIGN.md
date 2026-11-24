# PHASETRACE Technical Design

The control plane owns mission lifecycle and intervention state. `ProductManager` orchestrates mission execution while `AgentRunner`, `WorkspaceExecutor`, `IndependentEvaluator`, lifecycle, abnormal-event and episode components retain their existing responsibilities.

The built-in demo uses actual task fixtures and tools. Live mode uses the existing Groq provider abstraction. The HTTP adapter normalizes validated external events into `TrajectoryEvent` records.

Prediction is persisted independently from evaluation. Evaluation is performed after execution against immutable hidden assets and allowlisted artifacts.
