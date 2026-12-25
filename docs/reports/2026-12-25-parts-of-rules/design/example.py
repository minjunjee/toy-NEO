import pickle, random, sys
from cuts_read import D
import joined_tasks as j, matrix as m
M=j.Maker(D,j.RE_ARC,None) if not getattr(j,"MAKER",None) and hasattr(j,"Maker") else None
