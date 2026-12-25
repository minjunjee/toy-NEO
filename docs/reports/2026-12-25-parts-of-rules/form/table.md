# What should stand between "choose something" and "do something with it"

Small world: 8 x 8 grids, 4 to 6 objects, 14 choices (largest, smallest, blue, red, green ones, touching the rim, topmost, bottommost, leftmost, rightmost, tallest, widest, full rectangles, of a colour that occurs once) and 13 actions (erase, keep only, paint red, paint 4, paint 6, grey out the others, move down, move left, frame, ray down, fill the rows, mirror to the other side, copy to the right).
108 pairings are practised and 51 (seed 0) or 52 are kept back (a third). One choice and one action are practised in two pairings only. The seed changes the pictures, the pairings kept back, the two rare pieces and the start of the network.
All numbers measured: whole answer right in percent, test pictures never trained on, on which no other of the 181 rules gives the same answer. 4,096 questions a number (about 1.5 points either way), 512 where a list is found by running (about 3 points). Two numbers = seed 0 / seed 1, one number = seed 0 only.
Every run: 10,000 updates of 192 questions, 2.9 M parameters, 2 codes a step from one book of 256, two shown pairs a step, each read alone. Script: train.py, measure.py, scenes.py in this folder; `OTHERS=0.5 ./go.sh drawn 0 10000`.

## Pairings met and never met

*own* = the asked rule's own two pairs are shown. *others* = the choice is shown by two rules with the same choice and other actions, the action by two rules with the same action and other choices. *by running* = the own pairs are shown but not read: all 14 x 13 lists of fixed programs are run on them, the best is kept. *fixed* = one fixed program a choice and one an action, taken from met rules.

| | met, own | met, others | NEVER met, own | NEVER met, others | NEVER met, own, by running | NEVER met, fixed | choice met in two pairings, others | ... own | action met in two pairings, others | ... own |
|---|---|---|---|---|---|---|---|---|---|---|
| **Trained with own demonstrations and those of other rules, half and half** | | | | | | | | | | |
| a side by side, no grid between | 95.7 / 95.8 | 97.9 / 97.4 | 29.8 / 23.6 | 68.8 / 74.3 | 73.8 / 83.4 | 76.7 / 85.3 | 65.7 / 56.9 | 1.0 / 3.7 | 70.9 / 81.0 | 27.3 / 21.3 |
| a as the outside plan has it: all codes of all four pairs, nobody says which pair shares what | 96.6 | 96.1 | 17.8 | 35.8 | - | - | 8.3 | 1.1 | 21.2 | 24.2 |
| b written grid only: picture with the chosen things painted in one marking colour | 49.3 | 41.1 | 18.9 | 38.2 | 34.2 | 39.9 | 27.0 | 0.9 | 97.3 | 48.2 |
| b written grid only: the network finds its own use of the ten colours | 28.3 | 25.9 | 2.2 | 5.5 | 7.6 | 7.2 | 1.4 | 1.5 | 6.8 | 6.0 |
| c original picture + the choice drawn | 91.5 / 94.0 | 93.3 / 95.4 | 24.0 / 32.5 | 92.6 / 94.4 | 96.5 / 96.7 | 99.1 / 99.3 | 93.5 / 85.3 | 1.0 / 3.5 | 93.2 / 94.7 | 26.5 / 16.1 |
| d as c, random choice in the practice of the action | 93.4 / 90.2 | 95.2 / 91.6 | 28.9 / 23.4 | 94.5 / 89.3 | 96.7 / 94.5 | 99.3 / 97.7 | 95.3 / 29.6 | 0.9 / 2.3 | 95.4 / 91.3 | 21.2 / 7.3 |
| **Trained with own demonstrations only** | | | | | | | | | | |
| a side by side | 96.5 / 96.9 | 95.1 / 87.2 | 33.7 / 30.5 | 78.3 / 60.2 | 79.9 / 60.9 | 87.4 / 62.0 | 68.8 / 22.0 | 0.8 / 4.2 | 86.3 / 58.3 | 21.9 / 17.9 |
| c original picture + the choice drawn | 92.1 | 92.4 | 27.7 | 91.6 | 95.3 | 99.0 | 88.7 | 1.1 | 92.9 | 36.0 |
| d as c, random choice | 92.3 | 92.7 | 26.2 | 91.8 | 95.5 | 98.7 | 95.6 | 0.7 | 93.4 | 30.9 |
| c, and the reader first writes what was chosen in the shown pair, then reads one step at a time | 96.8 / 95.4 | 97.0 / 94.4 | 90.8 / 85.3 | 97.3 / 93.5 | 95.7 / 96.1 | 99.9 / 98.3 | 85.3 / 86.3 | 50.7 / 78.5 | 97.7 / 94.7 | 97.9 / 91.2 |
| the same, one code a step out of a book of 64 | 96.3 / 93.8 | 97.1 / 93.7 | 92.5 / 84.8 | 96.7 / 92.0 | 94.7 / 94.9 | 99.6 / 98.4 | 83.2 / 63.6 | 51.4 / 60.1 | 97.8 / 94.5 | 97.1 / 92.9 |
| **Own demonstrations only, and what stands between is NOT known on most questions** | | | | | | | | | | |
| c's form, known on no question (the choice drawn is still asked as a question of its own) | 91.6 / 88.1 | 33.8 / 27.7 | 11.4 / 13.2 | 9.5 / 5.7 | 5.1 / 10.0 | 8.3 / 11.5 | 1.4 / 1.1 | 1.0 / 1.1 | 9.9 / 8.9 | 15.4 / 9.2 |
| c's form, known on 10% | 93.6 / 90.6 | 43.9 / 48.8 | 26.8 / 25.4 | 25.5 / 29.5 | 21.1 / 32.8 | 26.7 / 30.8 | 21.4 / 2.2 | 2.9 / 3.9 | 39.1 / 43.7 | 22.4 / 19.8 |
| d's form, known on 10%, random choice handed there | 90.2 / 89.2 | 56.1 / 39.6 | 20.4 / 16.7 | 47.2 / 26.6 | 57.2 / 28.9 | 61.2 / 29.0 | 45.4 / 1.3 | 2.6 / 1.0 | 72.0 / 24.8 | 30.3 / 11.4 |
| known on 10%; on the rest the reader's own guess of what was chosen is taken for the truth | 90.0 / 92.6 | 87.7 / 88.6 | 84.2 / 84.0 | 84.5 / 86.7 | 89.8 / 88.5 | 93.7 / 94.5 | 59.4 / 67.0 | 42.0 / 64.8 | 89.6 / 92.6 | 89.9 / 89.7 |
| the same guess, but known only on 22 of the 108 rules and never on the other 86 | 72.9 | 49.6 | 47.0 | 42.5 | 69.9 | 73.3 | 0.2 | 0.9 | 7.2 | 6.0 |

## The steps alone, and wrong pieces

Pairings never met, demonstrations of other rules, unless the column says own. *still right* must be near 0. *another choice handed*: step 2 gets the drawing of another choice; it follows it or ignores it (gives the asked rule's answer).

| | choice step, met, own | choice step, never, own | choice step, never, others | action step on the true choice | wrong choice program: still right | wrong choice program: still right, met, own | wrong action program: still right | another choice handed: follows | ... ignores | random objects handed: follows |
|---|---|---|---|---|---|---|---|---|---|---|
| **Trained with own demonstrations and those of other rules, half and half** | | | | | | | | | | |
| a side by side, no grid between | 96.1 / 96.5 | 51.8 / 38.6 | 96.7 / 97.2 | - / - | 0.5 / 0.2 | 1.4 / 1.1 | 0.0 / 0.0 | - / - | - / - | - / - |
| a as the outside plan has it: all codes of all four pairs, nobody says which pair shares what | 96.9 | 38.5 | 97.6 | - | - | - | - | - | - | - |
| b written grid only: picture with the chosen things painted in one marking colour | 95.9 | 42.3 | 96.3 | 39.7 | 0.1 | 0.2 | 0.0 | 38.6 | 0.0 | 32.0 |
| b written grid only: the network finds its own use of the ten colours | 23.2 | 5.6 | 20.5 | - | 0.9 | 7.6 | 0.0 | - | - | - |
| c original picture + the choice drawn | 91.4 / 93.7 | 23.5 / 34.4 | 92.6 / 94.6 | 99.6 / 99.6 | 0.9 / 0.3 | 1.3 / 0.6 | 0.0 / 0.0 | 99.6 / 99.6 | 0.0 / 0.0 | 99.6 / 99.6 |
| d as c, random choice in the practice of the action | 93.5 / 89.8 | 28.6 / 24.7 | 94.4 / 89.0 | 99.7 / 99.8 | 1.0 / 0.8 | 1.2 / 1.0 | 0.0 / 0.0 | 99.7 / 99.8 | 0.0 / 0.0 | 99.6 / 99.7 |
| **Trained with own demonstrations only** | | | | | | | | | | |
| a side by side | 96.0 / 97.0 | 43.4 / 49.8 | 96.2 / 96.4 | - / - | 0.3 / 0.2 | 2.1 / 2.1 | 0.0 / 0.2 | - / - | - / - | - / - |
| c original picture + the choice drawn | 92.1 | 27.6 | 91.7 | 99.7 | 0.7 | 1.2 | 0.0 | 99.6 | 0.0 | 99.5 |
| d as c, random choice | 92.1 | 25.3 | 91.7 | 99.7 | 1.0 | 1.1 | 0.0 | 99.7 | 0.0 | 99.7 |
| c, and the reader first writes what was chosen in the shown pair, then reads one step at a time | 96.9 / 95.3 | 90.7 / 87.0 | 97.7 / 93.8 | 99.5 / 99.4 | 0.2 / 0.3 | 0.4 / 0.5 | 0.0 / 0.0 | 99.5 / 99.5 | 0.0 / 0.0 | 99.4 / 99.4 |
| the same, one code a step out of a book of 64 | 96.3 / 93.8 | 92.7 / 86.6 | 97.1 / 92.7 | 99.5 / 99.1 | 0.3 / 0.3 | 0.5 / 0.7 | 0.0 / 0.0 | 99.6 / 99.0 | 0.0 / 0.0 | 99.5 / 98.9 |
| **Own demonstrations only, and what stands between is NOT known on most questions** | | | | | | | | | | |
| c's form, known on no question (the choice drawn is still asked as a question of its own) | 71.8 / 57.7 | 24.2 / 22.7 | 67.1 / 48.9 | - / - | 1.7 / 0.8 | 54.4 / 40.1 | 0.0 / 0.0 | - / - | - / - | - / - |
| c's form, known on 10% | 88.4 / 85.2 | 47.1 / 37.5 | 87.0 / 84.2 | - / - | 1.8 / 0.7 | 45.6 / 30.4 | 0.0 / 0.0 | - / - | - / - | - / - |
| d's form, known on 10%, random choice handed there | 69.6 / 46.6 | 26.5 / 16.7 | 66.7 / 35.5 | - / - | 2.7 / 1.4 | 24.1 / 33.4 | 0.0 / 0.0 | - / - | - / - | - / - |
| known on 10%; on the rest the reader's own guess of what was chosen is taken for the truth | 88.7 / 90.6 | 83.0 / 84.4 | 85.8 / 91.0 | 97.1 / 93.6 | 1.7 / 0.7 | 1.8 / 1.5 | 0.0 / 0.2 | 97.6 / 93.5 | 0.1 / 0.1 | 97.3 / 90.8 |
| the same guess, but known only on 22 of the 108 rules and never on the other 86 | 62.9 | 48.4 | 55.1 | 72.5 | 1.5 | 8.6 | 0.1 | 74.7 | 0.3 | 64.3 |

## Codes

*same program* = two pairs of one piece with different partners write the very same codes for that step (in brackets: pairs of different pieces). *commonest* = share of a piece's pairs that write its commonest program.

| | choice: same program | (other choice) | choice: commonest | different commonest | action: same program | (other action) | action: commonest | different commonest  | reader says what was chosen in a shown pair: met | ... never met |
|---|---|---|---|---|---|---|---|---|---|---|
| **Trained with own demonstrations and those of other rules, half and half** | | | | | | | | | | |
| a side by side, no grid between | 0.9 / 1.3 | 0.0 / 0.0 | 4.3 / 5.7 | 14 of 14 / 14 of 14 | 38.3 / 36.0 | 0.0 / 0.0 | 50.6 / 48.3 | 13 of 13 / 13 of 13 | - / - | - / - |
| a as the outside plan has it: all codes of all four pairs, nobody says which pair shares what | 1.2 | 0.0 | 4.7 | 14 of 14 | 20.1 | 0.0 | 34.7 | 13 of 13 | - | - |
| b written grid only: picture with the chosen things painted in one marking colour | 2.1 | 0.0 | 6.8 | 14 of 14 | 9.0 | 0.0 | 19.7 | 13 of 13 | - | - |
| b written grid only: the network finds its own use of the ten colours | 2.9 | 0.7 | 7.9 | 12 of 14 | 6.3 | 0.0 | 13.5 | 13 of 13 | - | - |
| c original picture + the choice drawn | 0.7 / 0.9 | 0.0 / 0.0 | 3.7 / 4.4 | 14 of 14 / 14 of 14 | 17.0 / 51.1 | 0.0 / 0.0 | 26.2 / 58.2 | 13 of 13 / 13 of 13 | - / - | - / - |
| d as c, random choice in the practice of the action | 0.7 / 11.4 | 0.0 / 0.2 | 4.0 / 24.7 | 14 of 14 / 14 of 14 | 30.5 / 21.8 | 0.0 / 0.0 | 42.6 / 32.8 | 13 of 13 / 13 of 13 | - / - | - / - |
| **Trained with own demonstrations only** | | | | | | | | | | |
| a side by side | 2.2 / 1.4 | 0.0 / 0.0 | 6.9 / 5.7 | 14 of 14 / 14 of 14 | 7.1 / 3.3 | 0.0 / 0.0 | 15.4 / 9.1 | 13 of 13 / 13 of 13 | - / - | - / - |
| c original picture + the choice drawn | 0.7 | 0.0 | 3.3 | 14 of 14 | 30.5 | 0.0 | 38.0 | 13 of 13 | - | - |
| d as c, random choice | 0.7 | 0.0 | 3.2 | 14 of 14 | 41.2 | 0.0 | 52.1 | 13 of 13 | - | - |
| c, and the reader first writes what was chosen in the shown pair, then reads one step at a time | 1.9 / 1.2 | 0.0 / 0.0 | 4.7 / 3.7 | 14 of 14 / 14 of 14 | 35.5 / 39.5 | 0.0 / 0.0 | 46.3 / 48.1 | 13 of 13 / 13 of 13 | 97.6 / 96.4 | 91.4 / 90.0 |
| the same, one code a step out of a book of 64 | 40.2 / 56.6 | 0.2 / 0.5 | 51.5 / 66.1 | 14 of 14 / 14 of 14 | 94.9 / 90.4 | 0.0 / 0.1 | 95.7 / 92.5 | 13 of 13 / 13 of 13 | 97.4 / 96.0 | 92.2 / 90.6 |
| **Own demonstrations only, and what stands between is NOT known on most questions** | | | | | | | | | | |
| c's form, known on no question (the choice drawn is still asked as a question of its own) | 30.2 / 11.2 | 2.6 / 1.5 | 43.6 / 21.9 | 13 of 14 / 12 of 14 | 0.4 / 0.3 | 0.0 / 0.0 | 6.5 / 5.6 | 13 of 13 / 13 of 13 | - / - | - / - |
| c's form, known on 10% | 18.1 / 2.5 | 0.5 / 0.1 | 31.6 / 7.8 | 14 of 14 / 14 of 14 | 0.5 / 1.1 | 0.0 / 0.0 | 7.6 / 8.6 | 13 of 13 / 13 of 13 | - / - | - / - |
| d's form, known on 10%, random choice handed there | 11.6 / 1.7 | 0.9 / 0.3 | 22.9 / 5.1 | 14 of 14 / 13 of 14 | 0.7 / 1.1 | 0.0 / 0.0 | 6.3 / 9.0 | 13 of 13 / 13 of 13 | - / - | - / - |
| known on 10%; on the rest the reader's own guess of what was chosen is taken for the truth | 9.3 / 2.6 | 0.1 / 0.0 | 17.1 / 5.1 | 14 of 14 / 14 of 14 | 11.1 / 13.5 | 0.0 / 0.0 | 19.8 / 22.5 | 13 of 13 / 13 of 13 | 94.4 / 91.7 | 89.8 / 87.9 |
| the same guess, but known only on 22 of the 108 rules and never on the other 86 | 5.2 | 0.2 | 13.7 | 13 of 14 | 7.8 | 0.0 | 16.7 | 13 of 13 | 77.2 | 73.0 |
