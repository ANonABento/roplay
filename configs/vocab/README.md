# Boosted word lists

Words the speech recognizer should favour. Nemotron is boosted with them; the Whisper re-check is
prompted with them plus the robot's last reply. Each file is one list:

```yaml
words: [burger, fries, Coke]
include: [core]          # optional: other lists pulled in
```

A session stacks layers (`roplay.voice.vocab.Vocab`), merged in this order, duplicates dropped:

| layer   | from                                              |
|---------|---------------------------------------------------|
| core    | always `core`                                     |
| role    | the role's `vocab:` names + its inline `hotwords:` |
| persona | `persona_<name>.yaml`, if it exists               |
| task    | `--vocab a,b` at start, or `Vocab.set_layer("task", [...])` while running |

Changing a layer while running re-boosts Nemotron in ~60 ms on the Thor (measured 53-66 ms for ~40 words), safe mid-turn.
Keep lists short and specific: on the G2 a strong boost with a broad list heard "Can you tell me
about the menu?" as "Coke meal about the menu.".
