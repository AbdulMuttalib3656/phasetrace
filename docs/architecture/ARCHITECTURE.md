# PHASETRACE Architecture

```text
UI
 ↓
API / Control Plane
 ↓
Mission Manager
 ├── Built-in Agent / Provider
 └── Generic Agent Adapter
 ↓
Sandbox / Workspace
 ↓
Canonical Trajectory
 ↓
Lifecycle + Abnormal Event Engine
 ↓
Reliability Assessment
 ↓
Intervention Policy
 ↓
Independent Evaluator
 ↓
SQLite Storage
 ↓
UI / Replay / Results
```

## Trust boundaries
The agent workspace is untrusted. Hidden evaluator assets are outside it and read-only. Evaluation receives only explicit task artifact allowlists. Adapter input cannot invoke tools. Browser data is escaped before rendering.

## Research boundary
The research engine remains available as a secondary capability. Its leakage, provenance, target, split and sufficiency rules are not relaxed by the product layer.
