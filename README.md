# SkyLine Travel Concierge (`ao-simulations-travel-agent`)

Real LLM-powered multi-tool Python agent (`openai` + `gpt-4o-mini` + `ddtrace.llmobs`) demonstrating the full **Datadog Agent Observability → Improve** lifecycle:

- **Tools:** `lookup_booking` (Read), `check_policy` (Read), `cancel_booking` (Stateful Write)
- **Baseline bug (`main`):** Immediately calls `cancel_booking` on cancellation requests without calling `check_policy` first — prematurely canceling non-refundable tickets with $150–$220 fees even when the customer asked for free cancellation or fee confirmation.
- **Evaluators → Insights → Fix with Bits → Simulations:** Verify candidate PRs safely in Datadog Managed Sandboxes with stateful read/write tool simulation.
