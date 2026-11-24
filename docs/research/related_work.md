# Related Work

PHASETRACE builds on established work showing that LLM agents can reason while acting in environments and that interactive agent benchmarks expose failures that are not visible in single-turn evaluation.

- **ReAct** introduced an interleaving of reasoning and actions for interactive language-model tasks. PHASETRACE uses an agent trajectory abstraction but studies a different question: prediction after an abnormal event rather than general task success. See Yao et al., *ReAct: Synergizing Reasoning and Acting in Language Models* (2022/ICLR 2023), arXiv:2210.03629.
- **AgentBench** evaluates LLMs as agents across multiple interactive environments and reports failure patterns. PHASETRACE similarly treats the agent/environment interaction as the primary data source, while focusing on lifecycle-conditioned recovery/escalation prediction. See Liu et al., *AgentBench: Evaluating LLMs as Agents* (2023/ICLR 2024), arXiv:2308.03688.
- **SWE-bench** demonstrates the value of realistic software-engineering environments for evaluating agents. PHASETRACE uses smaller controlled engineering fixtures so task identity, abnormal-event rules, and independent outcome checks can be frozen for a causal-agnostic predictive study. See Jimenez et al., *SWE-bench: Can Language Models Resolve Real-World GitHub Issues?* (2023), arXiv:2310.06770.
- Work such as **MIRAI** studies event forecasting with LLM agents. PHASETRACE is narrower: its event is an abnormal point in an agent trajectory and its target is recovery versus escalation after that event.

These references motivate the interactive-agent and event-forecasting framing; they do not establish PHASETRACE's hypotheses. The project makes no claim to be the first lifecycle-conditioned recovery predictor.

## Product positioning
The product implementation turns the trajectory/evaluation ideas above into an observable reliability control layer. This positioning does not add claims of novelty, safety guarantees, or universal framework support.
