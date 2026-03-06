"""
Lanceur pour l'entraînement court APHM — substitue config_aphm_test à config_train.
Usage : python tests/train_aphm_test.py
"""
import sys, os

# Add parent (root) directory to path
_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _root)
sys.path.insert(0, os.path.join(_root, 'configs'))

# Substitution du module config avant tout import de train_qc
import config_aphm_test as _cfg
sys.modules['config_train'] = _cfg

from train_qc import main
main()
