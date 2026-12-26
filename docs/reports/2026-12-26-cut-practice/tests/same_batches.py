"""same_batches.py <out of test_loader.py> <another>: are the ordinary sequences of the two the same, token for token?"""
import pickle, sys
a, b = (pickle.load(open(f, "rb")) for f in sys.argv[1:3]); same = [len(x) == len(y) and bool((x == y).all()) for x, y in zip(a, b)]
print(len(a), len(b), "batches,", sum(len(x) for x in a), "ordinary tokens; the same token for token:", sum(same), "| ALL THE SAME" if len(a) == len(b) and all(same) else "| DIFFERENT")
