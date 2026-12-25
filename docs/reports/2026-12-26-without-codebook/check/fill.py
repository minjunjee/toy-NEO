import sys
p=sys.argv[1]; x=open(p).read()
def r(a,b):
    global x
    assert x.count(a)==1,(x.count(a),a[:60]); x=x.replace(a,b)
r("Against that seed the same mark says \"no share\".","Against that seed the same mark says \"no share\". It also says \"no share\" against NEO s42 itself when its library is drawn a second time (measured here).")
r("""Question 3 against the mean of both NEO seeds: -9.3 [-18.8, -0.4]. That is under the 10 points the mark asks for, so "not decided". On the 123 grids all three runs were asked on: -8.5 [-20.6, 0.3].""",
"""Question 3, more readings of the same comparison (counted from measured answers):

| no codebook less | points | the mark |
|---|---|---|
| NEO s42, as reported | -11.8 [-21.4, -2.7] | share |
| NEO s42, library drawn again (72.3) | -6.5 [-17.5, 4.5] | no share |
| NEO s43 | -6.8 [-17.6, 3.1] | no share |
| mean of the two seeds as reported | -9.3 [-18.8, -0.4] | not decided |
| mean over two library draws of each, NEO s42 only | -9.0 [-19.1, 0.6] | no share |
| the same with s43 added to NEO's side | -7.8 [-17.4, 1.2] | no share |

"Share" comes only with the one library of s42 that was reported (and with its larger version from 24 readings). The run without a codebook is lower in every pairing at the report's settings, by 5 to 13 points. So I do not write "no share" but "not decided".""")
r("| no codebook, library from 24 readings | 7 | not rewritten |","| no codebook, library from 24 readings | 7 | 6 |")
r("Every difference is one grid of eight, and none changes a count.","Every difference is one grid of eight, and none changes a count. The lists of the repeats below: 9 of 10 (NEO s42, draw 6), and 12 of 14, 15 of 20 and 17 of 17 (no codebook, draws 6 and 7 and 24 readings) with exactly the same counts.")
r("NEO s42 @@NEOQ3@@ |","NEO s42 77.7, **72.3** with the library drawn again (-5.3 [-12.0, 0.0]) |")
r("- For question 3 it **is** larger than the tool's repetition. So the gap to NEO s42 is real for these two trainings. But NEO's two seeds differ by 5.0 points [-2.2, 12.0] themselves, and the gap to s43 cannot be told from chance.",
"- For question 3 the tool's own repetition is **not** small: drawing NEO s42's library again moves it by 5.3 points, as much as another training does (s42 to s43: -5.0 [-12.0, 2.2]). The gap of 11.8 is about twice that; the gaps of 6.5 and 6.8 are not clearly larger. The report gives no repetition for this question.")
r("in 12 and 13 cases in two draws, NEO's in 30 of 30 in both seeds.","in 12 and 13 cases in two draws, NEO's in 30 of 30 in both seeds and in 26 in the second draw of s42 (its exchanges then fall from 95 to 84 %).")
r("without it 66 % were solved, against 78 and 73 % in NEO's two seeds.\"","without it 66 % were solved (two draws of the library), against 78 and 72 % (two draws) and 73 % in NEO's two seeds.\"")
r("A second training without a codebook, with question 3 measured at the same settings, would decide it.","A second training without a codebook would help, with question 3 measured over several draws of the library for every run; one draw is too few.")
r("It did not (66.3).","It did not (66.3). For NEO s42, where I expected nothing, it did (72.3).")
r("One rewriting script stopped while printing, after its results were saved (two tasks have no new grids).","Two rewriting runs stopped while printing, after their results were saved (two tasks, b230c067 and d5d6de2d, have no new grids).")
open(p,'w').write(x)
