"""The base setting: kinds of training and their controls"""
from core import B
G = {"NEO": ([B+"s42", B+"s43"], [B+"spliced_off_s42", B+"spliced_off_s43"]), "NEO, practice first": ([B+"s42", B+"s43"], [B+"spliced_off_practice_s42", B+"spliced_off_practice_s43"]),
     "all six": ([B+"all6_s42", B+"all6_s43"], [B+"spliced_off_all6_s42"]), "all six, 22 kinds": ([B+"all6_s42", B+"all6_s43"], [B+"spliced_off_bank_all6_s42", B+"spliced_off_bank_all6_s43"]),
     "six vectors": ([B+"vectors_s42", B+"vectors_s43"], [B+"spliced_off_vectors_s42"])}
use = ["NEO", "all six", "all six, 22 kinds", "six vectors"]
