---
title: Incident Response Runbook
owner: Site Reliability
updated: 2026-06-30
---
# Incident Response Runbook

## Severity levels

Severity 1 means a full outage of the fleet control platform or a safety risk to robots in the field. Severity 2 means a degraded service affecting several customers. Severity 3 covers minor bugs with a workaround.

## Response times

For a Severity 1 incident the on-call engineer must acknowledge the page within 5 minutes and the incident commander opens a dedicated war room channel. Severity 2 incidents must be acknowledged within 30 minutes. Customer status page updates are posted every 30 minutes during a Severity 1 incident.

## After the incident

A blameless postmortem must be published within five business days of any Severity 1 or Severity 2 incident. The postmortem lists the timeline, the root cause, and action items with named owners.
