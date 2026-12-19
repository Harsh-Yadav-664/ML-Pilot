# Review an audit hypothesis in Python

Run the normal audit first. Use this optional second pass when you want a
record of which suspicions a provider proposed and which survived verification.
It selects from existing tests and cannot prove when a business process writes
a field that carries no timestamp. Ask the data owner for that evidence.

Run this example from backend in a Python 3.13 environment with the development
requirements. It uses synthetic inputs and configures only the offline stub.

```python
import asyncio
import pandas as pd
from ai.context_builder import ContextBuilder
from ai.gateway import AIGateway
from ml.audit import AuditInput, run_audit
from ml.audit.hypotheses import review_hypotheses

table = pd.DataFrame({"paid": [0, 1] * 30, "receipt": ["no", "yes"] * 30})
inputs = AuditInput(data=table, target="paid")
baseline = run_audit(inputs, ["leakage.target_copy"])
gateway = AIGateway(config=object())
assert gateway.list_providers() == ["stub"]
review = asyncio.run(review_hypotheses(inputs, gateway, ContextBuilder()))
print(baseline.findings[0].status, review.decision_mode, review.prompt_id)
```

The baseline finds the copy. The unconfigured stub makes no valid proposals
and reports fallback. Expect rejection warnings for its placeholder items.
An empty follow-up does not clear a baseline finding.
See tests/unit/test_audit_hypotheses.py for scripted proposals.

For an approved provider, pass the application's logged gateway and the
project's ContextBuilder with its privacy policy. Review routing and fallback
destinations first. The prompt contains visible names, types, optionally
null shares and row count, and name-check alerts. Column names themselves
can be confidential. Exclude identifiers through the project policy. The
gateway records the prompt ID. The application recorder retains the prompt
and response, so restrict access to those logs.

Up to eight proposals can request a target copy, a date after cutoff,
class-dependent missingness or a failing slice. Each confirmed finding has
a reproduction snippet and evidence containing source, action and prompt_id.
Check unavailable reasons, rejected count and decision mode separately.
Only single-column slice evidence qualifies. Multiple tests may point to the
same issue. Do not add follow-up counts to baseline counts.
