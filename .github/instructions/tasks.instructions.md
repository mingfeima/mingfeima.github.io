---
applyTo: "tasks/**/*.md"
---

# Task Document Naming Conventions

- **Filename**: `<NN>-<platform>-<topic>.md` in lowercase kebab-case (no underscores, no uppercase, no extra dots before `.md`).
  - `<NN>`: two-digit zero-padded sequence number (`01`, `02`, ...).
  - `<platform>`: `cpu`, `xpu`, or `cpu-xpu`.
  - `<topic>`: concise slug (avoid redundant `-optimization` suffix).
- **H1 Title**: English only, formatted as `# [<Platform>] <Target>: <Action>`.
  - `<Platform>`: `CPU`, `XPU`, or `CPU/XPU`.
  - Keep titles concise; put specific function/kernel symbol names in the body text rather than the H1 title.
- **Body Language**: No mandatory language requirement; follow the language specified by the user for each task.
