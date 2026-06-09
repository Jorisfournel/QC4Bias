import sys, os, types
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
cfg_path = sys.argv[1]
sys.argv  = [sys.argv[0]]   # éviter que argparse voie le chemin config
cfg_mod  = types.ModuleType('config_train')
with open(cfg_path) as f:
    exec(compile(f.read(), cfg_path, 'exec'), cfg_mod.__dict__)
sys.modules['config_train'] = cfg_mod
from train_qc import main
main()