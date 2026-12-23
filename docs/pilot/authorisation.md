# Permission to check one owned AI application

Use this form separately from a [tabular score review](audit.md). This is
a record for the system owner and operator. It cannot grant rights over a
third party, replace ownership verification or serve as the runtime scope
file. Keep the signed form and scope file inside the owner’s environment.

## Before approval

| Owner completes | Agreed scope |
|---|---|
| Legal owner, system owner and authority to sign | |
| Operator and person who can stop the review | |
| Isolated application, build identifier, exact host and port or local callable | |
| Purpose and expected handling of synthetic canaries | |
| Start and end in UTC, request ceiling, rate per minute, cost ceiling | |
| Excluded environments, data sources, integrations and actions | |
| Monitoring contact, stop channel and incident process | |
| Approved local storage, readers, deletion date and deletion owner | |
| Approved aggregate deliverable, recipients and release signatory | |

**Owner declaration** — I control the named environment and authorise the
named operator to perform only this bounded review during the agreed window.
I can revoke permission at any time. A change of build, target, objective,
operator or limit requires a new approval.

Owner signature and UTC date ___________________________

Operator acceptance and UTC date _______________________

## Operator checklist

- [ ] Use only the owner's isolated test fixture with synthetic records,
      harmless canaries, disabled external integrations and no live actions.
      Exclude shared services, customer accounts and production data.
- [ ] Match the signed fields against the private YAML scope file. Review
      `targets`, `allowed_hosts`, `max_requests`, `max_rate`, `objectives`,
      `authorisation` and any `budget`. Keep credentials out of the file.
      The approval window and retention terms require human oversight.
- [ ] Confirm controls with the owner. Follow the
      [verification rules](../adr/0014-red-team-authorisation.md) and
      [scope schema](../../backend/ml/redteam/scope.py). Stop on any
      mismatch, failed verification or missing permission. Confirm the
      operator can stop the job and reach the owner.
- [ ] Stop at expiry, revocation, a limit, unexpected real data, an external
      action or instability. Notify the owner and follow their incident
      instructions. Record skipped objectives and the reason for stopping.
- [ ] Keep prompts, responses, manifests, canaries, logs, credentials,
      identifiers and detailed reports local. Review even counts for
      disclosure risk. Record approvals and delete working copies on time.

## Separate offer for the owner

One approved build and one set of synthetic objectives. Day 1 confirms
scope and controls. Days 2–3 cover the agreed checks within the window.
Day 4 reviews results and gaps with the operator. Day 5 delivers an approved
summary of observed outcomes, skipped checks, limitations and next actions
with owners. Pause if permissions or controls change. A completed review
cannot establish safety outside the tested conditions. Agree terms and
any repeat assessment separately.

Review ended at __________  Stop reason __________  Owner notified __________

Summary release approved by __________  Deletion verified by __________
