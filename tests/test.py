import glob
import os
import sys

sys.path.insert(0, '/home/user/.binaryninja/plugins')

import binaryninja
import binuitka


root = os.path.abspath(os.path.dirname(__file__))

for lib in glob.glob(f'{root}/*/*.cpython-314-x86_64-linux-gnu.so'):
    print(f'Loading {lib!r}...')
    with binaryninja.load(lib, update_analysis=True) as bv:
        print(f'  Runing Binuitka against {bv!r}')
        task = binuitka.start_analysis(bv)
        task.join()
