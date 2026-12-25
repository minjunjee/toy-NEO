"""labels given blind, by number of the shuffled picture"""
import json
from pathlib import Path
HERE = Path("/data/minjun_dev/toy-NEO/runs_mdlarc/colour_codes")
NAMES = dict(FE="fill-enclosed", CS="complete-shape-or-pattern", DL="draw-line", RO="recolour-objects", RE="recolour-everything", MO="move-objects", CO="copy-objects", RM="remove", CU="cut-out", TW="turn-whole", TM="tile-or-mirror",
             SC="scale", CP="combine-panels", AN="answer-by-count-or-property", RA="rearrange", SU="surround", OT="other")
TEXT = """MO RA MO TM MO AN DL CS CS CS RO RO CO RM RM CS CP FE FE CU DL CS MO MO
RO DL DL DL SU FE AN SC AN DL RO DL RE CP CP MO FE DL DL RM CU CU RO CS
SU DL MO DL RO SC DL CO DL AN SC CS TM CS CP MO TM DL TW CO MO DL DL AN
DL RO DL DL SC DL RO CS DL CU CO CU MO MO DL RO TM CO AN DL MO CU TM SU
MO CO AN FE AN DL RA AN CS RM TM CP FE FE RO SU MO CU RO SC SC MO AN CP
FE DL SU FE AN SC DL DL AN CP RA FE RM TM DL FE SC RO RM CS FE FE SC MO
CS CO TM SC CU DL DL CS RO AN DL CP CP CU RO AN CO CO RA CP RO TM SU CU
CS CS DL CU CS AN CS SU FE FE RO CS DL RO AN CU AN AN RM MO RO SU DL TM
RE AN CS DL RA CS DL DL CS RE RO CU DL DL TM FE CO CU CS CO CP CO DL RM
RE CS SC MO DL TM DL FE CS DL CO CS CS RE FE TW AN DL TM MO DL TM DL RM
DL RE TW CU OT TM TM CP RA TM CO DL FE CP SU CU MO MO CU RA CO DL DL FE
DL CU CP RM CU SC SC CS DL TM RO SC CS MO FE DL TM DL MO CP FE DL CO DL
RO SU CS MO DL CS RO CU DL MO CU MO CS CO AN RE CS CO AN DL TW RO SC CP
SU AN DL SU DL FE SC CO SU AN AN TM CU AN SU DL CS SU TW AN DL CS TM CO
MO AN CU RO RA CP CU RA FE DL MO FE SC OT CP DL CU DL FE DL TM RA RO RA
DL RO RA DL DL SU DL CS CO AN SU CU CP RE DL SC RO CO CS FE SU DL SC TM
CU TM DL MO CU TW FE CS TW CO CU AN CO MO SC DL""".split()
order = json.loads((HERE / "sheets/order-SECRET.json").read_text()); assert len(TEXT) == 400 == len(order), len(TEXT)
LABEL = {t: NAMES[l] for t, l in zip(order, TEXT)}
if __name__ == "__main__":
    import collections; json.dump(LABEL, open(HERE / "out/labels.json", "w")); print(collections.Counter(LABEL.values()))
