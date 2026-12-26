import sys, os, random, json, re, subprocess
H = os.path.dirname(os.path.abspath(__file__)); d = json.load(open(H + "/../../design1/arc/count_training.json"))["some on every pair"]
named = {'045e512c','05f2a901','1a07d186','1f0c79e5','1f642eb9','2204b7a8','25d487eb','29ec7d0e','2bcee788','2dd70a9a','3345333e','3631a71a','363442ee','3906de3d','39e1d7f9','3e980e27','4093f84a','42a50994','444801d8','484b58aa','5168d44c','54d9e175','56dc2b01','673ef223','6855a6e4','6a1e5592','6c434453','6d0160f0','7ddcd7ec','7e0986d6','810b9b61','855e0971','88a10436','8e5a5113','928ad970','952a094c','98cf29f8','9dfd6313','a1570a43','a48eeaf7','a78176bb','b2862040','b8825c91','b8cdaf2b','ba97ae07','bd4472b8','beb8660c','c1d99e64','d687bc17','d6ad076f','d8c310e9'}
u = [t for t in d if t not in named and t < 'd8c3']; random.Random(2).shuffle(u); print(len(u), "unnamed (up to d8c3):", u[:14])
os.execv(sys.executable, [sys.executable, "-B", H + "/tasks.py", *u[:14]])
