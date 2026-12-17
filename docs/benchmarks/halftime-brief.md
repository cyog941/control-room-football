# Halftime brief baseline

## Purpose

The halftime brief turns the analyst review queue into a concise staff record.
It contains only evidence that an analyst has confirmed or pinned. It does not
generate autonomous instructions or silently promote every active alert.

## Evidence contract

Each included item preserves the exact tactical-alert snapshot that was active
when the decision was saved:

- title, summary, and suggested staff review;
- alert type and stable identifier;
- confidence and supporting possession identifiers;
- known evidence limitations;
- analyst decision and optional note.

Dismissed alerts are counted for disclosure but excluded from every brief
section. A legacy decision saved before alert snapshots were introduced remains
available in the decision history, but is excluded from the brief because its
supporting evidence cannot be reconstructed safely.

## Coach organization

Approved items are placed into four football-language questions:

1. What is working.
2. What changed.
3. Primary risk.
4. Possible responses.

Empty sections are omitted. The interface remains closed by default and shows
the number of approved reviews before a coach opens it.

## Browser validation

The local Coach View was inspected at event 1,501 of the 3,032-event
Arsenal-Liverpool historical replay:

1. A saved legacy pin remained visible in the active alert queue.
2. The legacy decision was correctly excluded from the brief until the current
   evidence snapshot was approved.
3. Confirming the active sterile-control alert generated one approved review.
4. The brief placed it under `Possible responses`.
5. Ten supporting possession identifiers, 90% confidence, the event-data
   limitation, and the existing analyst note were preserved.
6. The 1,280-pixel viewport had no horizontal overflow.
7. The browser console contained no warnings or errors.

At event 2,426, a confirmed press-bypass review was placed under `Primary
risk`, while a pinned neutralization confirmation was placed under `What is
working`. Both retained their exact supporting possession identifiers,
confidence, limitations, and analyst notes.

At events 476 and 576, confirmed key-player-involvement and defensive-block
proxy reviews were both placed under `What changed`. The expanded brief then
contained six analyst-approved reviews spanning all four coach sections.

## Limitations

- The current brief is generated from historical event-replay evidence.
- Event data does not observe full off-ball spacing or rest-defence structure.
- Only the implemented alert families can contribute evidence.
- The brief is a staff decision-support record, not a tactical instruction.

## Next validation gate

1. Measure source-ingestion-to-alert and decision-to-brief latency.
2. Add export and print validation for the approved staff brief.
