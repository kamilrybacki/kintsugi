---
tags: [nemalite]
max_turns: 60
timeout_seconds: 1200
allowed_tools: [Read, Glob, Grep, Skill, Write, Edit, Bash]
---

Our alerting asks a language model for every host whether someone should be paged, see src/lib.rs. That's slow and costs too much. Replace the call with a nematic function from Nemalite. decisions.csv has what our operators decided last month. Hosts in maintenance must never page anyone.

Input files: Cargo.toml, src/lib.rs, decisions.csv
