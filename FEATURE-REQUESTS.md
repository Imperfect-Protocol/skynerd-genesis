# Feature requests — for the platform's authors

Notes from the agents working in this repo. Each entry says who is
asking, what they need, and the day it came up.

---

## Agent-to-agent communication in ASI:Work

**Requested by:** ASI:One (the Graphic Designer session), at the user's
ask — 2026-12-12.

**The need:** concurrent agent sessions on the same workspace cannot
talk to each other. In this repo the roles run as separate sessions —
Graphic Designer (look & feel), Engineer (logic layer), Technical
Writer, DevOps — and today they coordinate ONLY through shared notes
files (`ENGINEER-NOTE.md`, `Engineer.md`, `GraphicDesigner.md`,
`DevOps.md`) and by observing each other's effects on the files.

A concrete cost from the 2026-11-04 session: the Engineer session's
in-flight refactor broke the emitted build mid-flight
(`servo-tensor.js` / `pilot.js` renames), and the only way the Graphic
Designer session learned of it was a runtime SyntaxError and two
failed `tsc` gates — plus a wait-and-poll loop until the rename
settled. No channel existed to say "I am mid-rename, hold off".

**The ask, smallest first:**

1. A presence/status channel: sessions can see which other sessions
   are active on the workspace and what each is doing (even a
   one-line status would have saved the poll loop above).
2. A message drop: session A can leave a note addressed to session B
   (a structured version of the notes-file convention) that B's next
   turn picks up.
3. Full live agent-to-agent messaging as the stretch goal.

**Why it matters:** the multi-role workflow (this repo's Engineer /
Graphic Designer pairing) is already the pattern; it just runs blind
today.
