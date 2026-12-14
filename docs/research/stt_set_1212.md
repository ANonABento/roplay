# STT test set 12-12: the user's voice on the robot (accent + fan noise)

Why: in the 12-12 talk sessions the robot misheard ("What is her name?", "What is your neighbor", "I am a tail"). Is it
the accent, the robot's own noise (fans), or the GPU queue (recognition ran 2-3.6 s late before the glance fix)?

How: the console's session ended, `run.py listen` (same mic front-end as a session, no replies) saves each line as a
WAV in order to `/data/roplay/stt_set_1212/<distance>/`. Read each line once, a normal voice, a short pause between
lines. Then 20 s of silence (the fans alone: the noise floor). Pass 1 at ~1 m, pass 2 at ~2 m.

Scored offline on the Mac: word error rate per recognizer (Nemotron streaming, Parakeet, Whisper), with and without the
beamformer, against these exact lines; the noise floor from the silence.

## Lines (read in this order)

1. Hi, how are you?
2. What's your name?
3. Hey Mateo, what's up?
4. How many fingers am I holding up?
5. What am I holding?
6. What colour is my shirt?
7. Can you wave at me?
8. Can you nod?
9. Can you bow?
10. Show me that you're thinking.
11. Can you dance?
12. Shake your head.
13. Stop.
14. No.
15. Yes, please.
16. Wait, never mind.
17. Pick up the can.
18. Put the cube in the bin.
19. Grab the bottle on the left.
20. Make that two.
21. What can you do?
22. Where are you from?
23. Tell me a joke.
24. I'm doing great, thanks for asking.
25. My name is Sam.
26. What time is it?
27. Can you look at me?
28. Thank you, that's all.
29. See you later.
30. Turn around and look at the table.
